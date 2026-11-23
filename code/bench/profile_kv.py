"""Where does a decoding pass spend its time? torch.profiler over a window of passes, per method and batch size.

Two questions from the RQ3 latency runs:
  F34  Spatial-KV's time is flat from batch 1 to 64: overhead-bound (CPU / kernel launches) or not?
  F36  at max batch Spatial-KV is 1.6-1.7x faster than StreamingLLM with the same 128 slots, although it does more
       work per layer (slot choice in every layer, explicit fp32 attention). StreamingLLM goes through
       F.scaled_dot_product_attention with a boolean mask, and the decode loops force its math kernel.

For each (method, batch) the same window of passes (--skip passes in, --active long, once the cache is full) runs
twice: once only timed (CUDA-synchronized at the window edges), once under the profiler. Generation stops after the
window. Reported per pass: wall ms (unprofiled), GPU kernel ms and kernel launches, GPU busy fraction (kernel / wall;
low = overhead-bound), and named ranges for the cache code (kv.assign, kv.attend, official kv.update) and the MLP.
On CUDA a third run of the window counts host syncs (torch.cuda.set_sync_debug_mode) by the Python line that caused
them: each one stalls the CPU until the GPU catches up, which makes time per pass independent of batch size.

  python bench/profile_kv.py --methods zipar16@spatial128fa1000,zipar16@streaming128 --batch-sizes 1,64,416
  -> results/profile_<host>.jsonl, results/profile/<method>_bs<B>.txt (top ops by GPU time)
"""
import argparse
import collections
import functools
import json
import os
import time
import warnings
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

import common as C
from autoregressive.models import gpt as G
from autoregressive.models import kv_cache as KV

RANGES = {"kv.assign": (KV.SlotTable, "assign"), "kv.attend": (KV.BudgetKVCache, "attend"),
          "kv.update(official)": (G.KVCache, "update"), "mlp": (G.FeedForward, "forward")}


def label_ranges():
    """Wrap the cache code and the MLP in named profiler ranges (no effect outside a profile)."""
    for name, (cls, attr) in RANGES.items():
        fn = getattr(cls, attr)

        @functools.wraps(fn)
        def wrapped(*a, _fn=fn, _name=name, **k):
            with record_function(_name):
                return _fn(*a, **k)
        setattr(cls, attr, wrapped)


class _WindowDone(Exception):
    pass


class Window:
    """Forward hook: times passes [skip, skip + active), calls prof.step() during it, then stops generation."""

    def __init__(self, gpt, device, skip, active):
        self.device, self.skip, self.active, self.prof, self.sync_debug = device, skip, active, None, False
        self.n, self.t0, self.wall = 0, None, None
        self._h = gpt.register_forward_hook(self._hook)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _hook(self, module, args, output):
        self.n += 1
        if self.n == self.skip:
            self._sync()
            self.t0 = time.perf_counter()
            if self.prof:
                self.prof.start()
            if self.sync_debug:
                torch.cuda.set_sync_debug_mode("warn")
        elif self.n == self.skip + self.active:
            if self.sync_debug:
                torch.cuda.set_sync_debug_mode("default")
            self._sync()
            self.wall = time.perf_counter() - self.t0
            if self.prof:
                self.prof.stop()
            raise _WindowDone

    def run(self, fn, prof=None, sync_debug=False):
        self.n, self.prof, self.sync_debug, self.wall = 0, prof, sync_debug, None
        try:
            fn()
        except _WindowDone:
            pass
        if self.wall is None:
            raise SystemExit(f"generation ended after {self.n} passes; lower --skip / --active")
        return self.wall

    def remove(self):
        self._h.remove()


def count_syncs(win, gen, active):
    """Host syncs per pass in the window, by the Python line that triggered them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        win.run(gen, sync_debug=True)
    where = collections.Counter(f"{os.path.basename(w.filename)}:{w.lineno}" for w in caught
                                if "synchroniz" in str(w.message))
    return {"syncs_per_pass": sum(where.values()) / active,
            "sync_sites": {k: v / active for k, v in where.most_common(8)}}


def _dev_us(e, total=False):
    for a in (("device_time_total", "cuda_time_total") if total else ("self_device_time_total", "self_cuda_time_total")):
        if hasattr(e, a):
            return getattr(e, a)
    return 0.0


def summarize(prof, active):
    # On CUDA each record_function range appears twice: a CPU range and a GPU annotation (device type CUDA) that
    # spans the range's kernels on the GPU timeline. Kernel time must skip the annotations, or it double-counts.
    kernels = [e for e in prof.events() if e.device_type == DeviceType.CUDA and e.name not in RANGES]
    gpu_ms = sum(e.time_range.elapsed_us() for e in kernels) / 1000 / active
    ranges = {}
    for e in prof.key_averages():
        if e.key in RANGES:
            r = ranges.setdefault(e.key, {"cpu_ms": 0.0, "gpu_span_ms": 0.0, "calls": e.count / active})
            if e.cpu_time_total:
                r["cpu_ms"] = e.cpu_time_total / 1000 / active
            else:                                       # the GPU annotation: wall span of the range on the GPU
                r["gpu_span_ms"] = _dev_us(e, True) / 1000 / active
    top = sorted((e for e in prof.key_averages() if e.key not in RANGES),
                 key=lambda e: _dev_us(e) or e.self_cpu_time_total, reverse=True)[:12]
    ops = [{"op": e.key, "gpu_ms": _dev_us(e) / 1000 / active, "cpu_ms": e.self_cpu_time_total / 1000 / active,
            "calls": e.count / active} for e in top]
    return {"gpu_kernel_ms_per_pass": gpu_ms, "kernels_per_pass": len(kernels) / active, "ranges": ranges,
            "top_ops": ops}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt-model", default="GPT-XL", choices=list(C.DEFAULT_CKPT))
    p.add_argument("--gpt-ckpt", default=None)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--methods", default="zipar16@spatial128fa1000,zipar16@streaming128,zipar16@masked")
    p.add_argument("--batch-sizes", default="1,64,416")
    p.add_argument("--skip", type=int, default=200, help="passes before the window (the 128-slot cache is full "
                   "after ~130 passes in raster order)")
    p.add_argument("--active", type=int, default=20, help="passes in the window")
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = C.pick_device(args.device)
    env = C.env_info(device)
    out = Path(args.out or C.CODE_ROOT / "results" / f"profile_{env['host'].split('.')[0]}.jsonl")
    tables = out.parent / "profile"
    tables.mkdir(parents=True, exist_ok=True)
    label_ranges()
    gpt = C.load_gpt(device, args.gpt_model, args.gpt_ckpt, args.image_size, precision=args.precision)
    win = Window(gpt, device, args.skip, args.active)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    print(f"device={device} ({env.get('device_name')})  torch={env['torch']}  window: passes {args.skip}.."
          f"{args.skip + args.active}  -> {out}", flush=True)

    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        labels = torch.randint(0, 1000, (bs,), generator=torch.Generator().manual_seed(args.seed)).to(device)
        for m in args.methods.split(","):
            kind, window, kv = C.parse_method(m)
            gen = functools.partial(C.generate_tokens, gpt, labels, kind, window, cfg_scale=args.cfg_scale, kv=kv)
            rec = {"method": m, "batch_size": bs, "gpt_model": args.gpt_model, "skip": args.skip,
                   "active": args.active, "env": env}
            try:
                win.run(gen)                                   # warm-up (allocator, kernels)
                wall = win.run(gen)                            # timed, no profiler
                prof = profile(activities=acts, record_shapes=False)
                win.run(gen, prof)                             # the hook starts and stops it around the window
                rec.update(status="ok", wall_ms_per_pass=1000 * wall / args.active, **summarize(prof, args.active))
                rec["gpu_busy"] = rec["gpu_kernel_ms_per_pass"] / rec["wall_ms_per_pass"]
                if device.type == "cuda":
                    rec.update(count_syncs(win, gen, args.active))
                key = "self_device_time_total" if any(hasattr(e, "self_device_time_total")
                                                       for e in prof.key_averages()[:1]) else "self_cuda_time_total"
                (tables / f"{m}_bs{bs}.txt").write_text(prof.key_averages().table(
                    sort_by=key if device.type == "cuda" else "self_cpu_time_total", row_limit=25))
            except Exception as e:
                if not C.is_oom(e):
                    raise
                rec.update(status="oom", error=str(e).splitlines()[0][:300])
            finally:
                C.free_kv_cache(gpt)
                C.empty_cache(device)
            C.append_jsonl(out, rec)
            if rec["status"] == "ok":
                r = rec["ranges"]
                parts = "  ".join(f"{k} {v['gpu_span_ms']:.2f}/{v['cpu_ms']:.2f}" for k, v in r.items())
                print(f"{m:>26} bs={bs:<4} wall {rec['wall_ms_per_pass']:7.2f} ms/pass  gpu {rec['gpu_kernel_ms_per_pass']:7.2f}"
                      f"  busy {rec['gpu_busy']:.0%}  kernels {rec['kernels_per_pass']:.0f}"
                      f"  syncs {rec.get('syncs_per_pass', float('nan')):.0f}  | gpu-span/cpu ms: {parts}", flush=True)
                for site, n in rec.get("sync_sites", {}).items():
                    print(f"{'':>30}sync {n:5.1f}/pass at {site}", flush=True)
            else:
                print(f"{m:>26} bs={bs:<4} OOM", flush=True)
    win.remove()


if __name__ == "__main__":
    main()
