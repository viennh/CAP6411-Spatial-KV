# Budgeted KV cache with pluggable eviction policies (Spatial-KV project).
#
# The official KVCache stores every position in a [B, H, max_seq, D] buffer. BudgetKVCache stores at
# most `budget` positions per layer in a physically smaller [B, H, budget, D] buffer; each slot is
# tagged with the global position it holds (`pos`, -1 = empty). A query at position t may attend to
# slot s iff 0 <= pos[s] <= t, so any decoding order (raster, ZipAR rows, SJD drafts) works, and
# rewriting a position (SJD drafts) reuses its slot. Keys are stored after RoPE, so evicting a token
# never changes the encoding of the ones that stay.
#
# When the cache is full, a new position takes the slot with the lowest policy priority. These are
# never evicted: the condition prefix (class / text tokens), positions written in the current
# forward, and anything the policy marks as protected.
#
# Policies (all at the same per-layer budget, counted in tokens incl. the prefix):
#   full      - no eviction (budget = sequence length); reference for correctness tests
#   masked    - not a budgeted cache: the official KVCache with unwritten positions masked out of attention
#               (gpt.py, Transformer.mask_unwritten). Same attention as 'full', on the official fast path
#   window    - prefix + most recent tokens (sliding window)
#   streaming - StreamingLLM: prefix + `n_sink` first image tokens + most recent tokens
#   h2o       - H2O: prefix + `recent` most recent + heavy hitters by accumulated attention.
#               Needs attention probabilities, so attention is computed explicitly (math path).
#               Simplification vs. the paper: one eviction decision per layer (scores summed over
#               heads and batch) instead of per head, so all heads of a layer share slots.
#   spatial   - Spatial-KV, geometry-only score (alpha = 0 in S_k = alpha*A_k + beta/(1+d_k) + gamma*R_k):
#               prefix + `n_sink` sinks + the tokens with the highest beta/(1+d_k) + gamma*R_k, where d_k is
#               the 2D grid distance from cached token k to the token(s) being generated in this forward
#               (several for ZipAR rows / SJD drafts: the nearest one counts) and R_k = pos/seq_len is a
#               small recency tie-break. With `future` (spec suffix "f"), d_k is instead the distance to
#               the nearest not-yet-generated grid position, i.e. how soon token k is next needed: in
#               raster order the row above stays at distance 1 until the front passes below it.
#               With `alpha` > 0 (suffix "a<alpha>") the attention term is added: alpha * A_k, where A_k is
#               token k's mean attention probability per query that could see it (summed over heads and
#               batch, like H2O), divided by the current maximum over evictable tokens (not the prefix or
#               sinks, which absorb most attention) so it lies in [0, 1] like 1/(1+d_k).
#               Raw accumulated attention (H2O's score) favours old tokens just because more queries saw
#               them; the per-query mean does not. Needs explicit attention, so like H2O it decides per layer.
#
# Position-only policies make the same decision in every layer, so it is computed once per forward
# (in layer 0) and shared. Slot selection runs on-device (no host syncs).
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoregressive.models import gpt as _gpt   # ATTN_IMPL (gpt imports this module lazily: no cycle)


@dataclass
class KVConfig:
    policy: str = "full"         # full | masked | window | streaming | h2o | spatial
    budget: int = 0              # tokens kept per layer (incl. prefix); ignored for 'full'
    n_sink: int = 4              # streaming: image tokens kept as attention sinks
    recent: int = -1             # h2o: recent-window size (default: half the budget)
    h2o_sink: int = 0            # h2o ablation: image tokens kept as attention sinks (paper H2O: none)
    h2o_mean: bool = False       # h2o ablation: score = mean attention per query that could see the token (as
                                 # Spatial-KV's A_k) instead of the paper's accumulated sum
    beta: float = 1.0            # spatial: weight of the 2D proximity term 1/(1+d_k)
    gamma: float = 0.01          # spatial: weight of recency R_k = pos/seq_len (tie-break)
    future: bool = False         # spatial: d_k to the nearest future position instead of the current target
    alpha: float = 0.0           # spatial: weight of the normalized attention term A_k (0 = geometry only)
    every: int = 1               # decide evictions every N passes (window / streaming / spatial; not with SJD)
    share: bool = False          # spatial, alpha > 0: one decision per pass for all layers, on A_k summed over layers
    stats_on_decide: bool = False  # spatial, alpha > 0, every > 1: collect A_k only on decision passes; the other
                                   # passes attend with F.scaled_dot_product_attention (fused under SKV_ATTN=fused)

    def describe(self):
        """Compact name that bench.common.parse_kv reads back, e.g. window128, streaming128s8, h2o128r32."""
        if self.policy in ("full", "masked"):
            return self.policy
        name = f"{self.policy}{self.budget}"
        if self.policy in ("streaming", "spatial") and self.n_sink != 4:
            name += f"s{self.n_sink}"
        if self.policy == "h2o" and self.h2o_sink:
            name += f"s{self.h2o_sink}"
        if self.policy == "h2o" and self.recent >= 0:
            name += f"r{self.recent}"
        if self.policy == "h2o" and self.h2o_mean:
            name += "m"
        if self.policy == "spatial" and self.future:
            name += "f"
        if self.policy == "spatial" and self.alpha:
            name += f"a{self.alpha:g}"
        if self.policy == "spatial" and self.share:
            name += "x"
        if self.every > 1:
            name += f"e{self.every}"
        if self.stats_on_decide:
            name += "d"
        return name


class Policy:
    shared_across_layers = True
    needs_attn = False
    per_query_protection = False   # protected() depends on the query position (H2O's recent window)

    def __init__(self, cfg: KVConfig, prefix_len: int, grid_w: int = 0, seq_len: int = 0):
        self.cfg = cfg
        self.prefix_len = prefix_len
        self.grid_w = grid_w
        self.seq_len = seq_len

    def begin(self, input_pos):
        """Called once per forward, before any slot is assigned, with all positions written in it."""

    def protected(self, pos, cur_pos):
        return torch.zeros_like(pos, dtype=torch.bool)

    def priority(self, pos, acc, cur_pos, cnt=None):
        """Higher = keep. pos: [S] long, acc: [S] float accumulated attention, cur_pos: 0-dim,
        cnt: [S] float number of (query, head, batch) rows that could see each slot."""
        return pos.float()


class FullPolicy(Policy):
    pass


class WindowPolicy(Policy):
    pass  # priority = recency


class StreamingPolicy(Policy):
    def protected(self, pos, cur_pos):
        return (pos >= self.prefix_len) & (pos < self.prefix_len + self.cfg.n_sink)


class H2OPolicy(Policy):
    shared_across_layers = False
    needs_attn = True
    per_query_protection = True

    def __init__(self, cfg, prefix_len, **kw):
        super().__init__(cfg, prefix_len, **kw)
        self.recent = cfg.recent if cfg.recent >= 0 else (cfg.budget - prefix_len) // 2

    def protected(self, pos, cur_pos):
        keep = pos > cur_pos - self.recent
        if self.cfg.h2o_sink:
            keep = keep | ((pos >= self.prefix_len) & (pos < self.prefix_len + self.cfg.h2o_sink))
        return keep

    def priority(self, pos, acc, cur_pos, cnt=None):
        # sum (paper): old tokens score high just because more queries saw them; mean removes that bias
        return acc / cnt.clamp(min=1) if self.cfg.h2o_mean else acc


class SpatialPolicy(StreamingPolicy):
    """Spatial-KV; protects the same sinks as StreamingLLM (finding F7). Geometry-only when alpha = 0."""

    def __init__(self, cfg, prefix_len, **kw):
        super().__init__(cfg, prefix_len, **kw)
        self.needs_attn = cfg.alpha > 0
        # with share, layer 0 decides for all layers; every layer still adds its attention to the one table
        self.shared_across_layers = not self.needs_attn or cfg.share

    def begin(self, input_pos):
        # The geometric score depends only on the position, so it is tabulated once per forward for every
        # position and looked up per slot. begin() runs in every layer when alpha > 0 (per-layer tables);
        # all layers of one forward get the same input_pos tensor, so the table is reused across them.
        # Key on identity AND the tensor's version counter: vanilla's decode loop advances input_pos in
        # place (`input_pos += 1`), so the same object reappears every pass with new values.
        key = (id(input_pos), input_pos._version)
        if key == getattr(self, "_begun", None):
            return
        self._begun = key
        self._begun_ref = input_pos          # keep it alive so its id is not reused by another tensor
        # query at position p generates image token p - prefix_len + 1
        tgt = (input_pos - self.prefix_len + 1).clamp(min=0)
        fr, fc = (tgt // self.grid_w)[None, :].float(), (tgt % self.grid_w)[None, :].float()
        allpos = torch.arange(self.seq_len, device=input_pos.device)
        idx = (allpos - self.prefix_len).clamp(min=0)       # cache position k holds image token k - prefix_len
        r, c = (idx // self.grid_w)[:, None].float(), (idx % self.grid_w)[:, None].float()
        if not self.cfg.future:
            d = ((r - fr) ** 2 + (c - fc) ** 2).sqrt()
        else:
            # nearest future position: the rest of the front's row (cols >= fc), or the next row
            same_row = ((fr - r) ** 2 + (fc - c).clamp(min=0) ** 2).sqrt()
            d = torch.minimum(same_row, fr + 1 - r)
        d = d.min(dim=1).values
        self.geo = self.cfg.beta / (1 + d) + self.cfg.gamma * allpos.float() / max(self.seq_len, 1)

    def priority(self, pos, acc, cur_pos, cnt=None):
        score = self.geo[pos.clamp(min=0)]
        if self.cfg.alpha > 0:
            # normalize over evictable tokens only: the prefix and sinks absorb most attention (up to half in
            # middle layers), so dividing by the max over all slots would squash A_k to ~0 for everything else
            evictable = pos >= self.prefix_len + self.cfg.n_sink
            seen = cnt > 0
            mean_att = torch.where(evictable & seen, acc / cnt.clamp(min=1), torch.zeros_like(acc))
            norm = mean_att / mean_att.max().clamp(min=1e-12)
            # a token no query has attended yet scores as the most attended one: with stats_on_decide the tokens
            # written since the last statistics pass (the front's neighbours) would otherwise score 0 and go first.
            # Without it every evictable token has been seen by the time a decision runs, so nothing changes.
            norm = torch.where(evictable & ~seen, torch.ones_like(norm), norm)
            score = score + self.cfg.alpha * norm
        return score


POLICIES = {"full": FullPolicy, "window": WindowPolicy, "streaming": StreamingPolicy, "h2o": H2OPolicy,
            "spatial": SpatialPolicy}


class SlotTable:
    """Which global position each cache slot holds, plus per-slot accumulated attention."""

    def __init__(self, n_slots, device):
        self.pos = torch.full((n_slots,), -1, dtype=torch.long, device=device)
        self.acc = torch.zeros(n_slots, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(n_slots, dtype=torch.float32, device=device)   # rows that could see the slot
        # every > 1: slots emptied ahead of time, taken in order; only their count lives on the host (no syncs)
        self.free_q = torch.arange(n_slots, device=device)
        self.free_n = n_slots
        self.queued = torch.ones(n_slots, dtype=torch.bool, device=device)
        self.decided = True   # host flag: did the last assign() score the slots (stats_on_decide reads it)

    def assign(self, input_pos, policy):
        """Pick a slot for each position in input_pos (rewrites reuse their slot). Returns [Q] slots.

        All Q positions at once: rewrites keep their slot, and the new positions take the free slots first,
        then the lowest-priority evictable ones. This equals assigning them one at a time, because no
        policy's priority depends on the query position. H2O's protected recent window does, so a
        multi-position H2O forward (ZipAR rows, SJD drafts) keeps the exact one-at-a-time rule."""
        if policy.cfg.every > 1:
            return self._assign_batched(input_pos, policy)
        self.decided = True
        policy.begin(input_pos)
        if policy.per_query_protection and input_pos.shape[0] > 1:
            return self._assign_sequential(input_pos, policy)
        pos = self.pos
        Q, S = input_pos.shape[0], pos.shape[0]
        match = pos[None, :] == input_pos[:, None]                      # [Q, S]
        has = match.any(dim=1)                                          # position already has a slot
        keep = match.any(dim=0) | ((pos >= 0) & (pos < policy.prefix_len)) | policy.protected(pos, input_pos.max())
        key = torch.where(keep, torch.full_like(self.acc, math.inf),
                          policy.priority(pos, self.acc, input_pos.max(), self.cnt).float())
        key = torch.where(pos < 0, torch.full_like(key, -1e30), key)    # free slots first
        cand = key.topk(min(Q, S), largest=False).indices               # ascending
        rank = (torch.cumsum((~has).long(), 0) - 1).clamp(min=0)        # i-th new position takes cand[i]
        slots = torch.where(has, match.float().argmax(dim=1), cand[rank])
        zero = torch.zeros_like(self.acc[slots])
        self.acc[slots] = torch.where(has, self.acc[slots], zero)
        self.cnt[slots] = torch.where(has, self.cnt[slots], zero)
        self.pos[slots] = input_pos.long()
        return slots

    def _assign_batched(self, input_pos, policy):
        """Decide evictions every `every` passes (F41: per-pass slot choice in every layer is what makes Spatial-KV
        launch-bound at small batch). When the queue of empty slots cannot hold this pass, score all slots once and
        empty enough low-priority ones for this pass and the next every - 1 of the same size; other passes take
        queued slots. Positions already cached keep their slot (ZipAR re-feeds a row's first token once the row above
        is done). The host only knows the queue length, not how many positions are rewrites, so each pass consumes Q
        queue entries; the ones a rewrite left unused stay empty and are reclaimed, before any token, at the next
        decision. On average ~(every - 1) * Q / 2 slots sit empty. SJD is refused (parse_method)."""
        Q, S = input_pos.shape[0], self.pos.shape[0]
        self.decided = self.free_n < Q
        if self.decided:
            policy.begin(input_pos)
            pos = self.pos
            # slots outside the queue, the prefix and the sinks: at least this many can be emptied or reclaimed
            evictable = S - self.free_n - policy.prefix_len - getattr(policy.cfg, "n_sink", 0)
            E = min(policy.cfg.every * Q - self.free_n, evictable)
            assert E >= Q - self.free_n, f"budget {S} too small for {Q} positions per pass"
            keep = self.queued | ((pos >= 0) & (pos < policy.prefix_len)) | policy.protected(pos, input_pos.max())
            key = torch.where(keep, torch.full_like(self.acc, math.inf),
                              policy.priority(pos, self.acc, input_pos.max(), self.cnt).float())
            key = torch.where((pos < 0) & ~self.queued, torch.full_like(key, -1e30), key)   # reclaim unused first
            victims = key.topk(E, largest=False).indices
            # index_fill_ passes the value as a kernel argument; x[idx] = scalar copies it from the host (a sync)
            self.pos.index_fill_(0, victims, -1)
            self.acc.index_fill_(0, victims, 0)
            self.cnt.index_fill_(0, victims, 0)
            self.queued.index_fill_(0, victims, True)
            self.free_q = torch.cat([self.free_q[:0].new_full((S - self.free_n - E,), -1),
                                     self.free_q[S - self.free_n:], victims])
            self.free_n += E
        start = S - self.free_n
        q = self.free_q[start:start + Q]
        match = self.pos[None, :] == input_pos[:, None]                 # [Q, S]
        has = match.any(dim=1)
        rank = (torch.cumsum((~has).long(), 0) - 1).clamp(min=0)        # i-th new position takes queue entry i
        slots = torch.where(has, match.float().argmax(dim=1), q[rank])
        self.queued.index_fill_(0, q, False)
        self.pos[slots] = input_pos.long()
        self.free_n -= Q
        return slots

    def _assign_sequential(self, input_pos, policy):
        S = self.pos.shape[0]
        written = torch.zeros(S, dtype=torch.bool, device=self.pos.device)
        slots = []
        for i in range(input_pos.shape[0]):
            p = input_pos[i]
            pos = self.pos
            match = pos == p
            free = pos < 0
            keep = written | ((pos >= 0) & (pos < policy.prefix_len)) | policy.protected(pos, p)
            key = torch.where(keep, torch.full_like(self.acc, math.inf), policy.priority(pos, self.acc, p, self.cnt).float())
            key = torch.where(free, torch.full_like(key, -1e30), key)
            key = torch.where(match, torch.full_like(key, -math.inf), key)
            s = key.argmin().view(1)
            self.acc.scatter_(0, s, torch.where(match[s], self.acc[s], torch.zeros_like(self.acc[s])))
            self.cnt.scatter_(0, s, torch.where(match[s], self.cnt[s], torch.zeros_like(self.cnt[s])))
            self.pos.scatter_(0, s, p.view(1).long())
            written.scatter_(0, s, torch.ones_like(written[s]))
            slots.append(s)
        return torch.cat(slots)


class KVManager:
    """Owns the per-layer caches and the policy; one instance per generate() call."""

    def __init__(self, cfg: KVConfig, n_layers, max_batch_size, max_seq_length, n_head, head_dim, dtype, device,
                 prefix_len, grid_w=0):
        self.cfg = cfg
        self.policy = POLICIES[cfg.policy](cfg, prefix_len, grid_w=grid_w, seq_len=max_seq_length)
        n_slots = max_seq_length if cfg.policy == "full" else min(cfg.budget, max_seq_length)
        min_slots = prefix_len + (cfg.n_sink if cfg.policy in ("streaming", "spatial") else 0) + 2
        if cfg.policy == "h2o":
            min_slots = prefix_len + cfg.h2o_sink + self.policy.recent + 2
        assert n_slots >= min_slots, f"budget {n_slots} too small for {cfg.describe()} (need >= {min_slots})"
        self.n_slots = n_slots
        shared = SlotTable(n_slots, device) if self.policy.shared_across_layers else None
        self.caches = [
            BudgetKVCache(self, i, max_batch_size, n_slots, n_head, head_dim, dtype,
                          shared if shared is not None else SlotTable(n_slots, device))
            for i in range(n_layers)
        ]
        self.last_slots = None


class BudgetKVCache(nn.Module):
    def __init__(self, manager, layer_idx, max_batch_size, n_slots, n_head, head_dim, dtype, table):
        super().__init__()
        self.manager = manager
        self.layer_idx = layer_idx
        self.table = table
        shape = (max_batch_size, n_head, n_slots, head_dim)
        self.register_buffer("k_cache", torch.zeros(shape, dtype=dtype, device=table.pos.device))
        self.register_buffer("v_cache", torch.zeros(shape, dtype=dtype, device=table.pos.device))

    def attend(self, q, k, v, input_pos, mask=None):
        """q, k, v: [B, H, Q, D] (RoPE applied); input_pos: [Q] global positions; mask: the model's causal-mask
        rows [B, 1, Q, max_seq] (only its prefix columns are used). Returns [B, H, Q, D]."""
        mgr, policy = self.manager, self.manager.policy
        if policy.shared_across_layers and self.layer_idx > 0:
            slots = mgr.last_slots
        else:
            slots = self.table.assign(input_pos, policy)
            mgr.last_slots = slots
        # plain index assignment, as the official KVCache: index_copy_ is ~60x slower on MPS
        self.k_cache[:, :, slots] = k
        self.v_cache[:, :, slots] = v

        pos = self.table.pos
        allowed = ((pos >= 0)[None, :] & (pos[None, :] <= input_pos[:, None]))[None, None]   # [1, 1, Q, S]
        P = policy.prefix_len
        if mask is not None and P > 1:
            # text-to-image: padded caption tokens are masked per sample in the model's causal mask; slots
            # holding prefix position p take its column p (slots of image tokens are unaffected)
            pre = mask[..., :P].bool()                                           # [B, 1, Q, P]
            is_pre = (pos >= 0) & (pos < P)
            col = pre.gather(-1, pos.clamp(0, P - 1).expand(*pre.shape[:-1], -1))  # [B, 1, Q, S]
            allowed = allowed & (~is_pre | col)
        if not policy.needs_attn or (policy.cfg.stats_on_decide and not self.table.decided):
            return F.scaled_dot_product_attention(q, self.k_cache, self.v_cache, attn_mask=allowed)
        scale = 1.0 / math.sqrt(q.shape[-1])
        if _gpt.ATTN_IMPL == "fused":   # no fp32 copy of the cache: bf16 matmul, fp32 softmax on the small scores
            att = torch.matmul(q, self.k_cache.transpose(-1, -2)).float() * scale
        else:
            att = torch.matmul(q.float(), self.k_cache.float().transpose(-1, -2)) * scale
        att = att.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        self.table.acc += att.sum(dim=(0, 1, 2))
        # rows (batch, head, query) that could see each slot
        rows = allowed.expand(q.shape[0], 1, -1, -1).float().sum(dim=(0, 1, 2)) * q.shape[1]
        self.table.cnt += rows
        return torch.matmul(att.to(v.dtype), self.v_cache)


def install(model, cfg: KVConfig, max_batch_size, max_seq_length, dtype):
    """Replace the model's per-layer KVCache with budgeted caches. Called from Transformer.setup_caches."""
    device = model.causal_mask.device
    head_dim = model.config.dim // model.config.n_head
    n_kv = model.config.n_kv_head or model.config.n_head
    assert n_kv == model.config.n_head, "BudgetKVCache assumes no GQA (true for all LlamaGen models)"
    grid_w = int(round(math.sqrt(model.config.block_size)))
    assert grid_w * grid_w == model.config.block_size, "Spatial-KV assumes a square token grid"
    mgr = KVManager(cfg, len(model.layers), max_batch_size, max_seq_length, model.config.n_head, head_dim, dtype,
                    device, prefix_len=model.cls_token_num, grid_w=grid_w)
    for layer, cache in zip(model.layers, mgr.caches):
        layer.attention.kv_cache = cache
    # Each cache points back to the manager; a manager -> caches link would make a reference cycle, which
    # only Python's cyclic GC frees, and it runs on object counts, not GPU memory. Across FID batches that
    # leaked one whole cache per batch (zipar16@full: OOM at ~90 GB). The layers own the caches from here.
    mgr.caches = None
    model.kv_manager = mgr
    return mgr
