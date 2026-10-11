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
#   window    - prefix + most recent tokens (sliding window)
#   streaming - StreamingLLM: prefix + `n_sink` first image tokens + most recent tokens
#   h2o       - H2O: prefix + `recent` most recent + heavy hitters by accumulated attention.
#               Needs attention probabilities, so attention is computed explicitly (math path).
#               Simplification vs. the paper: one eviction decision per layer (scores summed over
#               heads and batch) instead of per head, so all heads of a layer share slots.
#
# Position-only policies make the same decision in every layer, so it is computed once per forward
# (in layer 0) and shared. Slot selection runs on-device (no host syncs).
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KVConfig:
    policy: str = "full"         # full | window | streaming | h2o
    budget: int = 0              # tokens kept per layer (incl. prefix); ignored for 'full'
    n_sink: int = 4              # streaming: image tokens kept as attention sinks
    recent: int = -1             # h2o: recent-window size (default: half the budget)

    def describe(self):
        """Compact name that bench.common.parse_kv reads back, e.g. window128, streaming128s8, h2o128r32."""
        if self.policy == "full":
            return "full"
        name = f"{self.policy}{self.budget}"
        if self.policy == "streaming" and self.n_sink != 4:
            name += f"s{self.n_sink}"
        if self.policy == "h2o" and self.recent >= 0:
            name += f"r{self.recent}"
        return name


class Policy:
    shared_across_layers = True
    needs_attn = False

    def __init__(self, cfg: KVConfig, prefix_len: int):
        self.cfg = cfg
        self.prefix_len = prefix_len

    def protected(self, pos, cur_pos):
        return torch.zeros_like(pos, dtype=torch.bool)

    def priority(self, pos, acc, cur_pos):
        """Higher = keep. pos: [S] long, acc: [S] float accumulated attention, cur_pos: 0-dim."""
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

    def __init__(self, cfg, prefix_len):
        super().__init__(cfg, prefix_len)
        self.recent = cfg.recent if cfg.recent >= 0 else (cfg.budget - prefix_len) // 2

    def protected(self, pos, cur_pos):
        return pos > cur_pos - self.recent

    def priority(self, pos, acc, cur_pos):
        return acc


POLICIES = {"full": FullPolicy, "window": WindowPolicy, "streaming": StreamingPolicy, "h2o": H2OPolicy}


class SlotTable:
    """Which global position each cache slot holds, plus per-slot accumulated attention."""

    def __init__(self, n_slots, device):
        self.pos = torch.full((n_slots,), -1, dtype=torch.long, device=device)
        self.acc = torch.zeros(n_slots, dtype=torch.float32, device=device)

    def assign(self, input_pos, policy):
        """Pick a slot for each position in input_pos (rewrites reuse their slot). Returns [Q] slots."""
        S = self.pos.shape[0]
        written = torch.zeros(S, dtype=torch.bool, device=self.pos.device)
        slots = []
        for i in range(input_pos.shape[0]):
            p = input_pos[i]
            pos = self.pos
            match = pos == p
            free = pos < 0
            keep = written | ((pos >= 0) & (pos < policy.prefix_len)) | policy.protected(pos, p)
            key = torch.where(keep, torch.full_like(self.acc, math.inf), policy.priority(pos, self.acc, p).float())
            key = torch.where(free, torch.full_like(key, -1e30), key)
            key = torch.where(match, torch.full_like(key, -math.inf), key)
            s = key.argmin().view(1)
            self.acc.scatter_(0, s, torch.where(match[s], self.acc[s], torch.zeros_like(self.acc[s])))
            self.pos.scatter_(0, s, p.view(1).long())
            written.scatter_(0, s, torch.ones_like(written[s]))
            slots.append(s)
        return torch.cat(slots)


class KVManager:
    """Owns the per-layer caches and the policy; one instance per generate() call."""

    def __init__(self, cfg: KVConfig, n_layers, max_batch_size, max_seq_length, n_head, head_dim, dtype, device,
                 prefix_len):
        self.cfg = cfg
        self.policy = POLICIES[cfg.policy](cfg, prefix_len)
        n_slots = max_seq_length if cfg.policy == "full" else min(cfg.budget, max_seq_length)
        min_slots = prefix_len + (cfg.n_sink if cfg.policy == "streaming" else 0) + 2
        if cfg.policy == "h2o":
            min_slots = prefix_len + self.policy.recent + 2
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

    def attend(self, q, k, v, input_pos):
        """q, k, v: [B, H, Q, D] (RoPE applied); input_pos: [Q] global positions. Returns [B, H, Q, D]."""
        mgr, policy = self.manager, self.manager.policy
        if policy.shared_across_layers and self.layer_idx > 0:
            slots = mgr.last_slots
        else:
            slots = self.table.assign(input_pos, policy)
            mgr.last_slots = slots
        self.k_cache.index_copy_(2, slots, k)
        self.v_cache.index_copy_(2, slots, v)

        pos = self.table.pos
        allowed = (pos >= 0)[None, :] & (pos[None, :] <= input_pos[:, None])   # [Q, S]
        if not policy.needs_attn:
            return F.scaled_dot_product_attention(q, self.k_cache, self.v_cache, attn_mask=allowed[None, None])
        scale = 1.0 / math.sqrt(q.shape[-1])
        att = torch.matmul(q.float(), self.k_cache.float().transpose(-1, -2)) * scale
        att = att.masked_fill(~allowed[None, None], float("-inf")).softmax(dim=-1)
        self.table.acc += att.sum(dim=(0, 1, 2))
        return torch.matmul(att.to(v.dtype), self.v_cache)


def install(model, cfg: KVConfig, max_batch_size, max_seq_length, dtype):
    """Replace the model's per-layer KVCache with budgeted caches. Called from Transformer.setup_caches."""
    device = model.causal_mask.device
    head_dim = model.config.dim // model.config.n_head
    n_kv = model.config.n_kv_head or model.config.n_head
    assert n_kv == model.config.n_head, "BudgetKVCache assumes no GQA (true for all LlamaGen models)"
    mgr = KVManager(cfg, len(model.layers), max_batch_size, max_seq_length, model.config.n_head, head_dim, dtype,
                    device, prefix_len=model.cls_token_num)
    for layer, cache in zip(model.layers, mgr.caches):
        layer.attention.kv_cache = cache
    model.kv_manager = mgr
    return mgr
