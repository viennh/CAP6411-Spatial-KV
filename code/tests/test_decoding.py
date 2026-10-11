"""CPU correctness tests for the budgeted KV cache and SJD, on a tiny random LlamaGen (fp32).

  /opt/anaconda3/envs/spatialkv/bin/python tests/test_decoding.py
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1] / "LlamaGen-ZipAR"
sys.path.insert(0, str(ROOT))

from autoregressive.models.gpt import Transformer, ModelArgs  # noqa: E402
from autoregressive.models import generate as gen_vanilla  # noqa: E402
from autoregressive.models import generate_sjd as gen_sjd  # noqa: E402
from autoregressive.models import generate_zipar as gen_zipar  # noqa: E402
from autoregressive.models.kv_cache import KVConfig  # noqa: E402

torch.set_grad_enabled(False)


def tiny_model(vocab=64, grid=6, seed=0, std=0.3):
    torch.manual_seed(seed)
    m = Transformer(ModelArgs(dim=64, n_layer=3, n_head=4, vocab_size=vocab, block_size=grid * grid,
                              num_classes=10, cls_token_num=1, model_type="c2i"))
    for p in m.parameters():  # LlamaGen zero-inits the head; use strong random weights instead
        nn.init.normal_(p, std=std)
    return m.eval()


def teacher_forced_logits(model, labels, tokens, cfg_scale=2.0):
    """Prefill + one-token-at-a-time decode over fixed tokens; returns [B, N, V] CFG logits."""
    B, N = tokens.shape
    cond = torch.cat([labels, torch.ones_like(labels) * model.num_classes])
    model.setup_caches(max_batch_size=2 * B, max_seq_length=1 + N, dtype=torch.float32)
    out = []
    logits, _ = model(None, cond, torch.arange(0, 1))
    out.append(logits[:, -1])
    for i in range(N - 1):
        x = tokens[:, i:i + 1]
        logits, _ = model(torch.cat([x, x]), None, torch.tensor([1 + i]))
        out.append(logits[:, -1])
    lg = torch.stack(out, 1)
    c, u = lg.chunk(2)
    return u + (c - u) * cfg_scale


def reference_mask(model, keep_fn, total):
    """Rewrite the official causal mask so query t only sees keep_fn(t) (simulated eviction)."""
    S = model.causal_mask.shape[-1]
    mask = torch.zeros(S, S, dtype=torch.bool)
    for t in range(total):
        for s in keep_fn(t):
            mask[t, s] = True
    model.causal_mask[:] = mask


def run_with_cfg(model, cfg, labels, tokens):
    model.kv_config = cfg
    try:
        return teacher_forced_logits(model, labels, tokens)
    finally:
        model.kv_config = None


def test_full_budget_matches_official():
    m = tiny_model()
    labels, tokens = torch.tensor([3, 7]), torch.randint(0, 64, (2, 36))
    ref = teacher_forced_logits(m, labels, tokens)
    for policy in ("full", "h2o"):
        cfg = KVConfig(policy=policy, budget=37 if policy == "h2o" else 0, recent=8)
        got = run_with_cfg(m, cfg, labels, tokens)
        err = (got - ref).abs().max().item()
        assert err < 1e-4, f"{policy} full-budget mismatch {err}"
        print(f"  {policy:9s} (budget >= seq) vs official: max |dlogit| = {err:.2e}")


def check_eviction(policy, budget, keep_fn, **kw):
    m = tiny_model(seed=1)
    labels, tokens = torch.tensor([1, 4, 9]), torch.randint(0, 64, (3, 36))
    got = run_with_cfg(m, KVConfig(policy=policy, budget=budget, **kw), labels, tokens)
    # reference: official cache + mask that hides exactly the evicted positions
    B, N = tokens.shape
    m.setup_caches(max_batch_size=2 * B, max_seq_length=1 + N, dtype=torch.float32)
    orig_setup = m.setup_caches
    reference_mask(m, keep_fn, 1 + N)
    m.setup_caches = lambda **k: None  # keep our mask (teacher_forced_logits would rebuild it)
    try:
        ref = teacher_forced_logits(m, labels, tokens)
    finally:
        m.setup_caches = orig_setup
    err = (got - ref).abs().max().item()
    assert err < 1e-4, f"{policy} mismatch {err}"
    print(f"  {policy:9s} budget={budget:<3} vs masked official: max |dlogit| = {err:.2e}")


def test_window_eviction():
    b = 10  # prefix (pos 0) + 9 most recent
    check_eviction("window", b, lambda t: sorted({0} | set(range(max(1, t - (b - 1) + 1), t + 1))))


def test_streaming_eviction():
    b, sinks = 12, 4  # prefix + sinks at positions 1..4 + 7 most recent
    recent = b - 1 - sinks
    check_eviction("streaming", b, lambda t: sorted({0} | set(range(1, min(t, sinks) + 1)) |
                                                   set(range(max(1, t - recent + 1), t + 1))), n_sink=sinks)


def test_budget_cache_is_small():
    m = tiny_model()
    m.kv_config = KVConfig(policy="window", budget=10)
    m.setup_caches(max_batch_size=4, max_seq_length=37, dtype=torch.float32)
    shapes = {tuple(l.attention.kv_cache.k_cache.shape) for l in m.layers}
    m.kv_config = None
    assert shapes == {(4, 4, 10, 16)}, shapes
    print(f"  window budget=10 allocates k_cache {shapes.pop()} (official: 40 slots)")


def test_sjd_greedy_equals_vanilla():
    m = tiny_model(seed=2)
    labels = torch.tensor([0, 5, 8])
    kw = dict(cfg_scale=2.0, temperature=1e-5, top_k=0, top_p=1.0, sample_logits=True)
    torch.manual_seed(0)
    van = gen_vanilla.generate(m, labels, 36, **kw)
    stats = {}
    torch.manual_seed(0)
    sjd = gen_sjd.generate(m, labels, 36, sjd_window=8, stats=stats, **kw)
    assert torch.equal(van.long(), sjd.long()), "greedy SJD differs from greedy vanilla"
    print(f"  greedy SJD == greedy vanilla; {stats['iterations'] + 1} forwards vs 36")


def test_sjd_distribution():
    """SJD must sample the same joint distribution as vanilla AR (speculative sampling is exact)."""
    m = tiny_model(vocab=8, grid=4, seed=3, std=0.6)
    n, N = 4000, 16
    labels = torch.full((n,), 2)
    kw = dict(cfg_scale=1.5, temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
    torch.manual_seed(1)
    van = gen_vanilla.generate(m, labels, N, **kw)
    torch.manual_seed(2)
    sjd = torch.cat([gen_sjd.generate(m, labels[:200], N, sjd_window=6, **kw) for _ in range(n // 200)])

    def tv(a, b, k):
        pa = torch.bincount(a, minlength=k).float() / len(a)
        pb = torch.bincount(b, minlength=k).float() / len(b)
        return 0.5 * (pa - pb).abs().sum().item()

    # marginals at every position + joints of adjacent pairs and of (row-above, current)
    worst_marg = max(tv(van[:, i], sjd[:, i], 8) for i in range(N))
    pair = lambda x, i, j: x[:, i] * 8 + x[:, j]
    worst_pair = max(max(tv(pair(van, i, i + 1), pair(sjd, i, i + 1), 64) for i in range(N - 1)),
                     max(tv(pair(van, i, i + 4), pair(sjd, i, i + 4), 64) for i in range(N - 4)))
    # noise floor: two independent vanilla sample sets
    torch.manual_seed(3)
    van2 = gen_vanilla.generate(m, labels, N, **kw)
    floor = max(tv(van[:, i], van2[:, i], 8) for i in range(N))
    floor_pair = max(tv(pair(van, i, i + 1), pair(van2, i, i + 1), 64) for i in range(N - 1))
    print(f"  max TV: marginal {worst_marg:.3f} (vanilla-vs-vanilla {floor:.3f}), "
          f"pair {worst_pair:.3f} (vanilla-vs-vanilla {floor_pair:.3f})")
    assert worst_marg < 2 * floor + 0.02 and worst_pair < 2 * floor_pair + 0.03, "SJD distribution differs"


def test_zipar_and_sjd_run_with_budget():
    m = tiny_model(seed=4)
    labels = torch.tensor([1, 2])
    kw = dict(cfg_scale=2.0, temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
    for cfg in (KVConfig("window", 16), KVConfig("streaming", 16), KVConfig("h2o", 16, recent=6)):
        m.kv_config = cfg
        m.reset_zipar(); m.zipar_window_size = 3
        z = gen_zipar.generate(m, labels, 36, **kw); m.reset_zipar()
        s = gen_sjd.generate(m, labels, 36, sjd_window=6, **kw)
        v = gen_vanilla.generate(m, labels, 36, **kw)
        assert z.shape == s.shape == v.shape == (2, 36)
    m.kv_config = None
    print("  vanilla / ZipAR / SJD run under window, streaming, h2o budgets")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} tests passed")
