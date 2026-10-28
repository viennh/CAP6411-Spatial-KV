# Speculative Jacobi Decoding (SJD) for LlamaGen class/text-conditional generation.
#   Teng et al., "Accelerating Auto-regressive Text-to-Image Generation with Training-free
#   Speculative Jacobi Decoding", 2024.  Reference code: github.com/tyshiwo1/Accelerating-T2I-AR-with-SJD
#
# Each iteration runs ONE forward pass over [last accepted token, d_1 .. d_{L-1}] where the d_j are
# draft tokens. Output j is the target distribution p_j for the token after input j. Draft d_j was
# sampled from q_j (the distribution produced for that position in an earlier iteration, or one-hot
# for a freshly initialised random token), and is accepted with probability min(1, p_{j-1}(d_j) /
# q_j(d_j)). At the first rejection the token is resampled from norm(max(0, p - q)), as in
# speculative sampling; if every draft is accepted a bonus token is sampled from the last output.
# Unaccepted outputs become the next iteration's drafts (the Jacobi update) and the window is
# refilled with uniformly random tokens. For LlamaGen the official code ends up with random init too
# (its 'repeat_horizon' scheme needs a latent width the LlamaGen sampler does not provide).
#
# With a batch, the accepted length is the minimum over the batch (as in the official code).
# LlamaGen's KV cache is indexed by position, so rejected drafts are simply overwritten next pass.
import torch
from torch.nn import functional as F

from autoregressive.models.generate import logits_to_probs, prefill


def _cfg_logits(model, x, input_pos, cfg_scale, cfg_flag):
    # Same attention kernel as the official vanilla/ZipAR decode loops (math SDPA on CUDA), so
    # latency comparisons are like for like; without it SJD alone would use flash/mem-efficient.
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
        if cfg_scale > 1.0:
            logits, _ = model(torch.cat([x, x]), cond_idx=None, input_pos=input_pos)
            cond_logits, uncond_logits = torch.split(logits, len(logits) // 2, dim=0)
            return uncond_logits + (cond_logits - uncond_logits) * cfg_scale if cfg_flag else cond_logits
        logits, _ = model(x, cond_idx=None, input_pos=input_pos)
        return logits


def _multinomial(probs):
    # probs: [..., V] -> [...]
    shape = probs.shape[:-1]
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).view(shape)


@torch.no_grad()
def generate(model, cond, max_new_tokens, emb_masks=None, cfg_scale=1.0, cfg_interval=-1,
             sjd_window=16, stats=None, **sampling_kwargs):
    """Same interface as generate.generate; returns [B, max_new_tokens] image tokens.

    sjd_window: tokens fed per forward (last accepted + window-1 drafts) = max tokens accepted per step.
    stats: optional dict, filled with {'iterations', 'accepted_per_iter'}.
    """
    if model.model_type == 'c2i':
        cond_combined = torch.cat([cond, torch.ones_like(cond) * model.num_classes]) if cfg_scale > 1.0 else cond
        T = 1
    elif model.model_type == 't2i':
        cond_combined = torch.cat([cond, torch.zeros_like(cond) + model.cls_embedding.uncond_embedding]) \
            if cfg_scale > 1.0 else cond
        T = cond.shape[1]
    else:
        raise Exception("please check model type")

    B = cond.shape[0]
    device = cond.device
    with torch.device(device):
        model.setup_caches(max_batch_size=B * 2 if cfg_scale > 1.0 else B,
                           max_seq_length=T + max_new_tokens, dtype=model.tok_embeddings.weight.dtype)
    if emb_masks is not None:
        emb = torch.cat([emb_masks, emb_masks]) if cfg_scale > 1.0 else emb_masks
        model.causal_mask[:, :, :T] = model.causal_mask[:, :, :T] * emb.unsqueeze(1)
        eye = torch.eye(model.causal_mask.size(1), model.causal_mask.size(2), device=device)
        model.causal_mask[:] = model.causal_mask * (1 - eye) + eye

    probs_kw = {k: v for k, v in sampling_kwargs.items() if k in ("temperature", "top_k", "top_p")}
    V = model.vocab_size
    N = max_new_tokens

    seq = torch.empty((B, N), dtype=torch.long, device=device)
    seq[:, :1] = prefill(model, cond_combined, torch.arange(0, T, device=device), cfg_scale, **sampling_kwargs)
    n = 1  # accepted image tokens

    drafts = torch.empty((B, 0), dtype=torch.long, device=device)
    draft_q = torch.empty((B, 0, V), dtype=torch.float32, device=device)
    accepted_per_iter = []
    while n < N:
        L = min(sjd_window, N - n)            # inputs this pass; outputs predict image indices n .. n+L-1
        n_draft = L - 1
        drafts, draft_q = drafts[:, :n_draft], draft_q[:, :n_draft]
        if drafts.shape[1] < n_draft:          # refill the window with uniform random drafts (one-hot q)
            k = n_draft - drafts.shape[1]
            rand = torch.randint(0, V, (B, k), device=device)
            drafts = torch.cat([drafts, rand], dim=1)
            draft_q = torch.cat([draft_q, F.one_hot(rand, V).float()], dim=1)

        x = torch.cat([seq[:, n - 1:n], drafts], dim=1)                       # [B, L]
        input_pos = torch.arange(T + n - 1, T + n - 1 + L, device=device)
        cfg_flag = not (cfg_interval > -1 and n > cfg_interval)
        logits = _cfg_logits(model, x, input_pos, cfg_scale, cfg_flag)        # [B, L, V]
        # flatten: LlamaGen's top-p filter scatters along dim 1, so it needs 2-D logits
        p = logits_to_probs(logits.float().reshape(-1, V), **probs_kw).view(B, L, V)

        # verify drafts d_1..d_{L-1} against p_0..p_{L-2}
        if n_draft > 0:
            p_d = p[:, :n_draft].gather(-1, drafts.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
            q_d = draft_q.gather(-1, drafts.unsqueeze(-1)).squeeze(-1)
            accept = torch.rand_like(p_d) < (p_d / q_d.clamp_min(1e-20)).clamp(max=1.0)
            # first rejection per sample (n_draft if none)
            rej = torch.where(~accept, torch.arange(n_draft, device=device).expand(B, -1),
                              torch.full_like(drafts, n_draft)).min(dim=1).values
            m = int(rej.min())                 # drafts accepted by every sample in the batch
        else:
            rej = torch.zeros(B, dtype=torch.long, device=device)
            m = 0
        # m accepted drafts + one more token from output m (resampled, a still-valid draft, or a bonus)
        if m < n_draft:
            res = (p[:, m] - draft_q[:, m]).clamp_min(0)
            # rows that did not reject here may have an all-zero residual (e.g. p == q); their sample
            # is discarded below, so fall back to p just to keep multinomial valid
            z = res.sum(-1, keepdim=True)
            res = torch.where(z > 0, res / z.clamp_min(1e-30), p[:, m])
            res_tok = _multinomial(res)
            # samples whose first rejection is later than m had their draft at m accepted
            extra = torch.where(rej == m, res_tok, drafts[:, m])
        else:
            extra = _multinomial(p[:, m])
        new = torch.cat([drafts[:, :m], extra[:, None]], dim=1)               # [B, m+1]
        seq[:, n:n + m + 1] = new
        n += m + 1
        accepted_per_iter.append(m + 1)

        # Jacobi update: outputs after the accepted ones, sampled from p, become the next drafts
        if m + 1 < L:
            q_next = p[:, m + 1:]
            drafts, draft_q = _multinomial(q_next), q_next
        else:
            drafts = torch.empty((B, 0), dtype=torch.long, device=device)
            draft_q = torch.empty((B, 0, V), dtype=torch.float32, device=device)

    if stats is not None:
        stats["iterations"] = len(accepted_per_iter)
        stats["accepted_per_iter"] = accepted_per_iter
    return seq
