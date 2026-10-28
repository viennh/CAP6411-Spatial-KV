"""Record-and-replay teacher forcing for any decoding order (vanilla raster or ZipAR rows).

record() runs a real decoder with the official cache and logs every GPT forward: its inputs,
positions, and how many of its outputs the decoder sampled (always the last n columns; ZipAR
puts the re-fed last token of a finished row first and does not sample it). replay() pushes
the same forwards through other caches in lockstep and yields the CFG log-probs of the sampled
columns, with the image-token index each one predicts. Inputs and positions are identical, so
any difference between caches comes from the cache alone.

Re-implementing ZipAR's schedule (stand-in first tokens, re-fed row ends) would risk drifting
from what ZipAR actually does; recording it does not.
"""
import contextlib

import torch
import torch.nn.functional as F

import common as C

DECODERS = ("vanilla", "zipar")   # SJD samples with its own acceptance rule, not via sample()


class Step:
    __slots__ = ("idx", "cond", "pos", "n_sampled", "probs")

    def __init__(self, idx, cond, pos):
        self.idx, self.cond, self.pos, self.n_sampled, self.probs = idx, cond, pos, 0, []


@contextlib.contextmanager
def _recording(model, steps, keep_probs):
    orig_forward = model.forward

    def forward(idx, cond_idx, input_pos=None, **kw):
        steps.append(Step(None if idx is None else idx.clone(), None if cond_idx is None else cond_idx.clone(),
                          input_pos.clone().view(-1)))
        return orig_forward(idx, cond_idx, input_pos, **kw)

    patched = []
    for mod in (C.gen_vanilla, C.gen_zipar):
        def sample(*a, _orig=mod.sample, **k):
            out = _orig(*a, **k)
            steps[-1].n_sampled += 1
            if keep_probs:
                steps[-1].probs.append(out[1].detach().clone())
            return out
        patched.append((mod, mod.sample))
        mod.sample = sample
    model.forward = forward
    try:
        yield
    finally:
        del model.forward                       # back to the class method
        for mod, orig in patched:
            mod.sample = orig


def record(model, labels, kind, window, cfg_scale=2.0, keep_probs=False):
    """Generate with the official cache; returns (raster tokens [B, N], list of Step)."""
    assert kind in DECODERS, f"replay supports {DECODERS}, not {kind!r}"
    steps = []
    with _recording(model, steps, keep_probs):
        tokens = C.generate_tokens(model, labels, kind, window, cfg_scale=cfg_scale)
    assert sum(s.n_sampled for s in steps) == tokens.shape[1], "every image token must be sampled once"
    return tokens.long(), steps


def _cache_set(model, kv, batch, seq_len, dtype):
    model.kv_config = kv
    model.setup_caches(max_batch_size=batch, max_seq_length=seq_len, dtype=dtype)
    model.kv_config = None
    # 'masked' keeps its written-position state on the model, so it travels with the cache set
    return [l.attention.kv_cache for l in model.layers], (model.mask_unwritten, model.kv_written)


@torch.no_grad()
def replay(model, steps, kv_list, batch, cfg_scale=2.0, device="cpu"):
    """Yields (tok_idx [n], [log-probs [B, n, V] per cache]) for each recorded forward.

    kv_list: None = the official cache, or a KVConfig (KVConfig('full') = no eviction, but only
    written positions are visible, unlike the official cache; see F3. KVConfig('masked') = the same
    attention on the official cache).
    """
    T = model.cls_token_num
    seq_len = T + model.block_size
    dtype = model.tok_embeddings.weight.dtype
    bb = 2 * batch if cfg_scale > 1 else batch
    with torch.device(device):
        sets = [_cache_set(model, kv, bb, seq_len, dtype) for kv in kv_list]
    for st in steps:
        n = st.n_sampled
        outs = []
        for cache_set, (masked, written) in sets:
            for l, c in zip(model.layers, cache_set):
                l.attention.kv_cache = c
            model.mask_unwritten, model.kv_written = masked, written
            logits, _ = model(st.idx, st.cond, st.pos)
            lg = logits[:, -n:].float() if n else logits[:, :0].float()
            if cfg_scale > 1:
                c, u = lg.chunk(2)
                lg = u + (c - u) * cfg_scale
            outs.append(F.log_softmax(lg, dim=-1))
        if n:
            yield st.pos[-n:] - T + 1, outs
    model.mask_unwritten, model.kv_written = False, None
