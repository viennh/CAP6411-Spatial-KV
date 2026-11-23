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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import replay as R  # noqa: E402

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
    for policy, kw in (("full", {}), ("h2o", {}), ("spatial", {}), ("spatial", dict(alpha=1.0, future=True))):
        cfg = KVConfig(policy=policy, budget=0 if policy == "full" else 37, recent=8, **kw)
        got = run_with_cfg(m, cfg, labels, tokens)
        err = (got - ref).abs().max().item()
        assert err < 1e-4, f"{cfg.describe()} full-budget mismatch {err}"
        print(f"  {cfg.describe():13s} (budget >= seq) vs official: max |dlogit| = {err:.2e}")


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


def spatial_keep_fn(budget, n_sink, future, grid=6, prefix=1, gamma=0.01):
    """Pure-Python simulation of SpatialPolicy under teacher forcing (one position per forward)."""
    seq = prefix + grid * grid              # cache length (max_seq_length); positions 0 .. seq-1
    kept, history = [], {}

    def prio(k, t):
        ki, ti = k - prefix, t - prefix + 1
        r, c, fr, fc = ki // grid, ki % grid, max(ti, 0) // grid, max(ti, 0) % grid
        if future:
            d = min(((fr - r) ** 2 + max(fc - c, 0) ** 2) ** 0.5, fr + 1 - r)
        else:
            d = ((r - fr) ** 2 + (c - fc) ** 2) ** 0.5
        return 1.0 / (1 + d) + gamma * k / seq

    for t in range(seq):
        if len(kept) >= budget:
            cand = [k for k in kept if k >= prefix + n_sink]
            kept.remove(min(cand, key=lambda k: prio(k, t)))
        kept.append(t)
        history[t] = sorted(kept)
    return lambda t: history[t]


def test_spatial_eviction():
    for future in (False, True):
        for b, sinks in ((12, 4), (10, 0)):
            check_eviction("spatial", b, spatial_keep_fn(b, sinks, future), n_sink=sinks, future=future)


def test_spatial_keeps_row_above_when_future_aware():
    """At budget < one row + 2, 'future' keeps the row-above tokens right of the front; 'cur' drops them."""
    keep_cur, keep_fut = spatial_keep_fn(9, 0, False), spatial_keep_fn(9, 0, True)
    t = 1 + 2 * 6 + 1                       # query generating image token (2, 2) -> row above is row 1
    right_above = {1 + 6 + c for c in range(3, 6)}   # cache positions of (1, 3..5)
    assert right_above <= set(keep_fut(t)), keep_fut(t)
    assert not right_above <= set(keep_cur(t)), keep_cur(t)
    print(f"  t={t}: cur keeps {keep_cur(t)}, future keeps {keep_fut(t)}")


def test_spatial_attention_accounting():
    """alpha > 0: per-layer tables; acc sums to one per (query, head, batch) row; cnt = rows that saw the slot."""
    m = tiny_model(seed=6)
    labels, tokens = torch.tensor([1, 3]), torch.randint(0, 64, (2, 36))
    m.kv_config = KVConfig("spatial", 37, alpha=1.0, future=True)
    try:
        teacher_forced_logits(m, labels, tokens)
        tables = [l.attention.kv_cache.table for l in m.layers]
    finally:
        m.kv_config = None
    rows = 2 * 2 * 4                                         # 2B (CFG) x 4 heads per query
    assert len({id(t) for t in tables}) == len(tables), "alpha > 0 must keep one slot table per layer"
    for t in tables:
        used = t.pos >= 0                                     # 37 slots, 36 positions written
        order = t.pos[used].argsort()
        pos, acc, cnt = t.pos[used][order], t.acc[used][order], t.cnt[used][order]
        assert torch.equal(pos, torch.arange(36)), pos
        assert abs(acc.sum().item() - rows * 36) < 1e-3, acc.sum()   # 36 queries, each softmax row sums to 1
        assert torch.equal(cnt, rows * (36 - pos).float()), cnt     # query t sees slots with pos <= t
        mean = acc / cnt
        assert (mean <= 1 + 1e-6).all()
    print(f"  per-layer tables; sum(acc) = {acc.sum().item():.1f} = {rows} rows x 36 queries; cnt exact")


def test_spatial_attention_term_changes_eviction():
    """Under eviction, alpha > 0 keeps different tokens per layer and differs from geometry-only."""
    m = tiny_model(seed=7)
    labels, tokens = torch.tensor([0, 5]), torch.randint(0, 64, (2, 36))
    kept = {}
    for a in (0.0, 4.0):
        m.kv_config = KVConfig("spatial", 14, alpha=a, future=True)
        try:
            teacher_forced_logits(m, labels, tokens)
            kept[a] = [frozenset(l.attention.kv_cache.table.pos.tolist()) for l in m.layers]
        finally:
            m.kv_config = None
    assert len(set(kept[0.0])) == 1, "geometry-only must share one decision across layers"
    assert len(set(kept[4.0])) > 1, "attention term should give per-layer decisions"
    assert set(kept[4.0]) != set(kept[0.0])
    print(f"  final kept sets: alpha=0 {sorted(kept[0.0][0])}; alpha=4 per layer "
          + " | ".join(str(sorted(k)) for k in kept[4.0]))


def test_budget_cache_is_small():
    m = tiny_model()
    m.kv_config = KVConfig(policy="window", budget=10)
    m.setup_caches(max_batch_size=4, max_seq_length=37, dtype=torch.float32)
    shapes = {tuple(l.attention.kv_cache.k_cache.shape) for l in m.layers}
    m.kv_config = None
    assert shapes == {(4, 4, 10, 16)}, shapes
    print(f"  window budget=10 allocates k_cache {shapes.pop()} (official: 40 slots)")


def test_budget_cache_freed_without_gc():
    # a replaced budgeted cache must be freed by refcounting alone (no manager <-> cache cycle)
    import gc
    import weakref
    m = tiny_model()
    gc.disable()
    try:
        for policy in ("full", "spatial"):
            m.kv_config = KVConfig(policy=policy, budget=0 if policy == "full" else 20, alpha=1.0 if policy == "spatial" else 0)
            m.setup_caches(max_batch_size=2, max_seq_length=37, dtype=torch.float32)
            refs = [weakref.ref(m.kv_manager)] + [weakref.ref(l.attention.kv_cache) for l in m.layers]
            m.kv_config = None
            m.setup_caches(max_batch_size=2, max_seq_length=37, dtype=torch.float32)   # replaces them
            alive = sum(r() is not None for r in refs)
            assert alive == 0, f"{policy}: {alive} manager/cache objects still alive after replacement"
    finally:
        gc.enable()
    print("  replaced budgeted caches are freed without the cyclic GC")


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
    for cfg in (KVConfig("window", 16), KVConfig("streaming", 16), KVConfig("h2o", 16, recent=6),
                KVConfig("spatial", 16), KVConfig("spatial", 16, future=True),
                KVConfig("spatial", 16, future=True, alpha=1.0)):
        m.kv_config = cfg
        m.reset_zipar(); m.zipar_window_size = 3
        z = gen_zipar.generate(m, labels, 36, **kw); m.reset_zipar()
        s = gen_sjd.generate(m, labels, 36, sjd_window=6, **kw)
        v = gen_vanilla.generate(m, labels, 36, **kw)
        assert z.shape == s.shape == v.shape == (2, 36)
    m.kv_config = None
    print("  vanilla / ZipAR / SJD run under window, streaming, h2o, spatial budgets")


def _record_tiny(kind, seed=5):
    m = tiny_model(seed=seed)
    m.zipar_window_size = 3
    labels = torch.tensor([2, 6])
    torch.manual_seed(0)
    tokens, steps = R.record(m, labels, kind, 3, cfg_scale=2.0, keep_probs=True)
    return m, labels, tokens, steps


def test_replay_reproduces_recorded_decoding():
    """Replaying the recorded forwards with the official cache gives exactly the sampled distributions."""
    for kind in R.DECODERS:
        m, labels, tokens, steps = _record_tiny(kind)
        recorded = [p for st in steps for p in st.probs]                 # one [B, V] per sampled token
        got = [lp[:, j].exp() for _, (lp,) in R.replay(m, steps, [None], 2) for j in range(lp.shape[1])]
        idx = torch.cat([ti for ti, _ in R.replay(m, steps, [None], 2)])
        err = max((a - b).abs().max().item() for a, b in zip(recorded, got))
        assert len(got) == 36 and sorted(idx.tolist()) == list(range(36)), (len(got), idx)
        assert err < 1e-5, f"{kind} replay mismatch {err}"
        print(f"  {kind:7s} {len(steps):2d} forwards, replay vs recorded probs: max |dp| = {err:.1e}")


def test_replay_full_cache_and_budget():
    """Vanilla: no-eviction cache == official. ZipAR: they differ (official attends to unwritten zero
    slots, F3). A budget >= sequence length must equal the no-eviction cache for both orders."""
    for kind in R.DECODERS:
        m, labels, tokens, steps = _record_tiny(kind)
        kvs = [None, KVConfig("full"), KVConfig("spatial", 37), KVConfig("streaming", 37)]
        d_off, d_bud = 0.0, 0.0
        for _, (off, full, sp, stm) in R.replay(m, steps, kvs, 2):
            d_off = max(d_off, (off - full).abs().max().item())
            d_bud = max(d_bud, (sp - full).abs().max().item(), (stm - full).abs().max().item())
        assert d_bud < 1e-4, f"{kind}: budget >= seq differs from full by {d_bud}"
        if kind == "vanilla":
            assert d_off < 1e-4, f"vanilla: full cache differs from official by {d_off}"
        print(f"  {kind:7s} max |dlogp|: official vs full {d_off:.1e}, budget>=seq vs full {d_bud:.1e}")


def test_vectorized_assign_matches_sequential():
    """SlotTable.assign places all positions of a forward at once; under eviction in ZipAR order (several
    positions per forward) it must keep exactly what one-at-a-time assignment keeps."""
    from autoregressive.models.kv_cache import SlotTable
    m, labels, tokens, steps = _record_tiny("zipar")
    kvs = [KVConfig("window", 12), KVConfig("streaming", 12), KVConfig("spatial", 12, future=True),
           KVConfig("spatial", 14), KVConfig("spatial", 12, future=True, alpha=1.0)]
    fast = [lp for _, lps in R.replay(m, steps, kvs, 2) for lp in lps]
    orig = SlotTable.assign
    SlotTable.assign = lambda self, ip, pol: (pol.begin(ip), self._assign_sequential(ip, pol))[1]
    try:
        slow = [lp for _, lps in R.replay(m, steps, kvs, 2) for lp in lps]
    finally:
        SlotTable.assign = orig
    err = max((a - b).abs().max().item() for a, b in zip(fast, slow))
    assert err < 1e-5, f"vectorized assign differs from sequential by {err}"
    print(f"  zipar order, budgets 12/14: vectorized vs sequential assign max |dlogp| = {err:.1e}")


def test_spatial_geometry_follows_in_place_input_pos():
    """vanilla's decode loop advances input_pos in place; SpatialPolicy's per-forward geometry cache must
    still recompute every pass. Greedy vanilla decoding under eviction must equal an uncached run."""
    from autoregressive.models.kv_cache import SpatialPolicy
    kw = dict(cfg_scale=2.0, temperature=1.0, top_k=0, top_p=1.0, sample_logits=False)
    labels = torch.tensor([1, 2])
    outs = []
    orig = SpatialPolicy.begin
    for cached in (True, False):
        if not cached:
            def uncached(self, input_pos):
                self._begun = None
                return orig(self, input_pos)
            SpatialPolicy.begin = uncached
        try:
            for cfg in (KVConfig("spatial", 12, future=True), KVConfig("spatial", 12, future=True, alpha=1.0),
                        KVConfig("spatial", 14)):
                m = tiny_model(seed=3)
                m.kv_config = cfg
                outs.append(gen_vanilla.generate(m, labels, 36, **kw))
                m.kv_config = None
        finally:
            SpatialPolicy.begin = orig
    n = len(outs) // 2
    for a, b in zip(outs[:n], outs[n:]):
        assert torch.equal(a, b), "cached geometry differs from recomputed geometry in vanilla decoding"
    print("  vanilla decode (in-place input_pos): cached spatial geometry = recomputed, 3 configs")


def test_masked_official_cache_equals_full():
    """'masked' (official KVCache, unwritten positions masked in the causal mask) must give the same attention
    as the budgeted no-eviction cache in ZipAR order, and leave vanilla (raster) unchanged."""
    for kind in R.DECODERS:
        m, labels, tokens, steps = _record_tiny(kind)
        d_full, d_off = 0.0, 0.0
        for _, (off, full, msk) in R.replay(m, steps, [None, KVConfig("full"), KVConfig("masked")], 2):
            d_full = max(d_full, (msk - full).abs().max().item())
            d_off = max(d_off, (msk - off).abs().max().item())
        assert not m.mask_unwritten and m.kv_written is None, "replay must not leave the mask switched on"
        assert d_full < 1e-4, f"{kind}: masked differs from full by {d_full}"
        if kind == "vanilla":
            assert d_off < 1e-4, f"vanilla: masked differs from official by {d_off}"
        else:
            assert d_off > 1e-2, f"zipar: masked should differ from official (F3), got {d_off}"
        print(f"  {kind:7s} max |dlogp|: masked vs full {d_full:.1e}, masked vs official {d_off:.1e}")
    # and it runs in every decoder, as the official cache does (no budgeted cache installed)
    m = tiny_model(seed=4)
    kw = dict(cfg_scale=2.0, temperature=1.0, top_k=0, top_p=1.0, sample_logits=True)
    m.kv_config = KVConfig("masked")
    m.reset_zipar(); m.zipar_window_size = 3
    z = gen_zipar.generate(m, torch.tensor([1, 2]), 36, **kw); m.reset_zipar()
    s = gen_sjd.generate(m, torch.tensor([1, 2]), 36, sjd_window=6, **kw)
    assert m.kv_manager is None and z.shape == s.shape == (2, 36)
    m.kv_config = None


def test_t2i_padding_mask_respected_by_all_caches():
    """Text-to-image: padded caption tokens are masked per sample. Budgeted caches (which build their own
    attention mask) must honour it, so with no eviction every cache gives the official greedy decoding."""
    torch.manual_seed(0)
    m = Transformer(ModelArgs(dim=64, n_layer=3, n_head=4, vocab_size=64, block_size=36, cls_token_num=4,
                              caption_dim=8, model_type="t2i"))
    for p_ in m.parameters():
        nn.init.normal_(p_, std=0.3)
    m.eval()
    cond = torch.randn(2, 4, 8)
    emb_masks = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])     # left padding, as LlamaGen's sampler does
    cond = cond * emb_masks[..., None]
    kw = dict(cfg_scale=1.0, temperature=1.0, top_k=0, top_p=1.0, sample_logits=False)

    def run(kind, kv, masks=emb_masks):
        m.kv_config = kv
        m.reset_zipar(); m.zipar_window_size = 3
        g = gen_vanilla if kind == "vanilla" else gen_zipar
        out = g.generate(m, cond, 36, emb_masks=masks, **kw)
        m.reset_zipar(); m.kv_config = None
        return out

    for kind in ("vanilla", "zipar"):
        ref = run(kind, None if kind == "vanilla" else KVConfig("masked"))
        for kv in (KVConfig("full"), KVConfig("masked"), KVConfig("streaming", 40), KVConfig("spatial", 40, alpha=1.0)):
            got = run(kind, kv)
            assert torch.equal(got, ref), f"{kind}@{kv.describe()}: greedy decoding differs from reference"
        assert not torch.equal(run(kind, KVConfig("full"), torch.ones_like(emb_masks)), ref), \
            "the padding mask has no effect, so this test proves nothing"
    print("  t2i (left-padded captions): full / masked / budget>=seq match the reference, vanilla and ZipAR")



def test_fused_attention_matches_math():
    """SKV_ATTN=fused (gpt.set_attn_impl) changes only the attention kernel: in fp32 every cache gives the same
    logits as the released math path, in raster and ZipAR order (on CUDA in bf16 they differ by rounding only)."""
    from autoregressive.models import gpt as G
    cfgs = [None, KVConfig("masked"), KVConfig("streaming", budget=20), KVConfig("spatial", budget=20, alpha=1000.0)]
    for kind in R.DECODERS:
        m, labels, tokens, steps = _record_tiny(kind)
        out = {}
        for impl in ("math", "fused"):
            G.set_attn_impl(impl)
            out[impl] = [o for _, o in R.replay(m, steps, cfgs, 2)]
        G.set_attn_impl("math")
        d = max((a - b).abs().max().item() for sa, sb in zip(out["math"], out["fused"]) for a, b in zip(sa, sb))
        assert d < 1e-4, f"{kind}: fused differs from math by {d}"
        print(f"  {kind:7s} max |dlogp| fused vs math over 4 caches: {d:.1e}")



def test_decide_every_n_passes():
    """KVConfig.every (spec suffix e<N>, F41): evictions decided every N passes from a queue of slots emptied ahead.
    (1) With room for every position it never evicts: same logits as the no-eviction cache (the official one
    attends unwritten slots in ZipAR order, F3). (2) With recency
    (StreamingLLM) it never drops the prefix / sinks or this pass's positions, caches each position once (also in
    ZipAR order, which re-feeds row starts), and in raster order keeps a subset of what every=1 keeps.
    (3) SJD is refused (it rewrites draft positions)."""
    from autoregressive.models.kv_cache import SlotTable, StreamingPolicy
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import common as C
    for kind in R.DECODERS:
        m, labels, tokens, steps = _record_tiny(kind)
        d = 0.0
        cfgs = [KVConfig("full"), KVConfig("spatial", budget=64, alpha=1000.0, every=4),
                KVConfig("spatial", budget=64, alpha=1000.0, share=True),
                KVConfig("spatial", budget=64, alpha=1000.0, every=4, share=True, stats_on_decide=True)]
        for _, (full, *rest) in R.replay(m, steps, cfgs, 2):
            for out in rest:
                d = max(d, (out - full).abs().max().item())
        assert d < 1e-4, f"{kind}: e4 / x / xe4d without eviction differ from the no-eviction cache by {d}"
    P, S, N = 1, 12, 37
    _, _, _, zsteps = _record_tiny("zipar")
    zipar_passes = [st.pos.clone() for st in zsteps]   # real ZipAR order: rows overlap and row starts are re-fed
    raster = [torch.tensor([i]) for i in range(N)]
    for passes in (raster, zipar_passes):
        tables = {e: (SlotTable(S, "cpu"), StreamingPolicy(KVConfig("streaming", budget=S, every=e), P, 6, N))
                  for e in (1, 3)}
        nxt = 0
        for ip in passes:
            nxt = max(nxt, int(ip.max()) + 1)
            for e, (tb, pol) in tables.items():
                slots = tb.assign(ip, pol)
                assert len(set(slots.tolist())) == len(slots), "a slot given twice in one pass"
                held = tb.pos[tb.pos >= 0].tolist()
                assert len(held) == len(set(held)), f"e={e}: a position cached twice"
                assert all(p in held for p in range(min(nxt, P + 4))), f"e={e}: prefix or sink evicted"
                assert all(p in held for p in ip.tolist()), f"e={e}: this pass's positions are not all cached"
            kept1 = set(tables[1][0].pos[tables[1][0].pos >= 0].tolist())
            kept3 = set(tables[3][0].pos[tables[3][0].pos >= 0].tolist())
            if passes is raster:   # ZipAR writes low positions late, so every=3 may briefly keep one every=1 dropped
                assert kept3 <= kept1, f"every=3 keeps {kept3 - kept1}, which every=1 evicted"
    try:
        C.parse_method("sjd16@streaming128e4")
        raise AssertionError("SJD with e<N> must be refused")
    except ValueError:
        pass
    assert C.parse_kv("spatial128fa1000e4").describe() == "spatial128fa1000e4"
    for spec in ("spatial128fa1000x", "spatial128fa1000xe4d", "spatial128fa1000e4d", "h2o128s4r32m", "h2o64m",
                 "h2o128s4", "h2o128r16"):
        assert C.parse_kv(spec).describe() == spec, spec
    for bad in ("streaming128x", "spatial128fx", "spatial128fa1000d", "streaming128m", "spatial128r8"):
        try:
            C.parse_kv(bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass
    # H2O ablation: s<n> keeps the sinks, the recent window survives, and the mean score is acc / cnt
    from autoregressive.models.kv_cache import H2OPolicy
    tb, pol = SlotTable(S, "cpu"), H2OPolicy(KVConfig("h2o", budget=S, recent=4, h2o_sink=2, h2o_mean=True), P)
    g = torch.Generator().manual_seed(0)
    for ip in raster:
        tb.assign(ip, pol)
        held = tb.pos[tb.pos >= 0].tolist()
        t = int(ip)
        assert all(p in held for p in range(min(t + 1, P + 2))), "h2o s2: prefix or sink evicted"
        assert all(p in held for p in range(max(0, t - 3), t + 1)), "h2o r4: recent window evicted"
        tb.acc += torch.rand(S, generator=g) * (tb.pos >= 0)
        tb.cnt += (tb.pos >= 0).float()
    assert torch.allclose(pol.priority(tb.pos, tb.acc, torch.tensor(N), tb.cnt), tb.acc / tb.cnt.clamp(min=1))
    print("  no eviction: e4, x, xe4d == full; streaming e3 invariants hold in raster and ZipAR order; SJD refused")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"all {len(tests)} tests passed")
