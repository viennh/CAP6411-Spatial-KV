"""Latency / memory benchmark for LlamaGen class-conditional decoding.

One JSON line per (method, batch size) is appended to --out, with per-run
timings plus summary statistics and the environment (GPU name, torch version).

Examples
  # ZipAR paper Table 1 setting (batch 1, cfg 2.0)
  python bench/latency.py --gpt-model GPT-XL --methods vanilla,zipar16,zipar14,zipar12
  # throughput sweep
  python bench/latency.py --methods vanilla,zipar16 --batch-sizes 1,8,32,64 --n-runs 3
  # SJD and KV-eviction baselines (method = <decoder>[@<kv policy><budget>])
  python bench/latency.py --methods sjd16,vanilla@window128,vanilla@streaming128,vanilla@h2o128
"""
import argparse
import statistics
from pathlib import Path

import torch

import common as C


def summarize(xs):
    return {
        "mean": statistics.fmean(xs),
        "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "median": statistics.median(xs),
        "min": min(xs),
    }


def bench_one(args, device, gpt, vq, tracker, kind, window, kv, bs, env):
    name = C.method_name(kind, window, kv)
    gen_kw = dict(cfg_scale=args.cfg_scale, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, kv=kv)
    # Fixed, reproducible class labels: same labels for every method at a given batch size.
    g = torch.Generator().manual_seed(args.seed)
    labels = torch.randint(0, 1000, (bs,), generator=g).to(device)

    record = {
        "method": name, "kind": kind, "window": window, "batch_size": bs,
        "kv": None if kv is None else vars(kv),
        "gpt_model": args.gpt_model, "image_size": args.image_size, "precision": args.precision,
        "cfg_scale": args.cfg_scale, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
        "n_warmup": args.n_warmup, "n_runs": args.n_runs, "seed": args.seed,
        "tag": args.tag, "env": env,
    }
    try:
        for i in range(args.n_warmup):
            torch.manual_seed(args.seed + 10_000 + i)
            C.generate_tokens(gpt, labels, kind, window, **gen_kw)

        ar_s, dec_s, steps, qtok, peaks = [], [], [], [], []
        tokens = None
        for i in range(args.n_runs):
            torch.manual_seed(args.seed + i)
            C.empty_cache(device)
            C.reset_peak_memory(device)
            tracker.reset()
            with C.Timer(device) as t_ar:
                tokens = C.generate_tokens(gpt, labels, kind, window, **gen_kw)
            with C.Timer(device) as t_dec:
                images = C.decode_tokens(vq, tokens, args.image_size)
            ar_s.append(t_ar.elapsed)
            dec_s.append(t_dec.elapsed)
            steps.append(tracker.steps)
            qtok.append(tracker.query_tokens)
            peaks.append(C.peak_memory(device, tracker))
            if args.verbose:
                print(f"  run {i}: ar {t_ar.elapsed:.3f}s  decode {t_dec.elapsed:.3f}s  steps {tracker.steps}", flush=True)

        total_s = [a + d for a, d in zip(ar_s, dec_s)]
        record.update(
            status="ok",
            ar_latency_s=summarize(ar_s), decode_latency_s=summarize(dec_s), total_latency_s=summarize(total_s),
            ar_latency_runs=ar_s, decode_latency_runs=dec_s,
            images_per_s=bs / statistics.fmean(total_s),
            ar_images_per_s=bs / statistics.fmean(ar_s),
            forward_passes=steps[0], forward_passes_all_equal=len(set(steps)) == 1,
            tokens_per_forward=(gpt.block_size) / steps[0],
            query_tokens_per_image=qtok[0],  # sequence-dim tokens summed over passes (prefill + decode)
            ms_per_step=1000 * statistics.fmean(ar_s) / steps[0],
            peak_mem_gb=max(peaks) / 2**30,
            kv_cache_gb=C.kv_cache_bytes(gpt) / 2**30,
            weights_gb=sum(p.numel() * p.element_size() for p in gpt.parameters()) / 2**30,
        )
        ref = C.PAPER_REF.get((args.gpt_model, name)) if bs == 1 and args.image_size == 384 else None
        if ref:
            record["paper_ref"] = ref
        if args.save_samples:
            from torchvision.utils import save_image
            out = Path(args.save_samples) / f"{args.gpt_model}_{name}_bs{bs}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            save_image(images.float().cpu(), out, nrow=min(bs, 8), normalize=True, value_range=(-1, 1))
    except Exception as e:  # keep sweeping past OOM at large batch
        if not C.is_oom(e):
            raise
        record.update(status="oom", error=str(e).splitlines()[0][:300])
    finally:
        C.free_kv_cache(gpt)
        C.empty_cache(device)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt-model", default="GPT-XL", choices=list(C.DEFAULT_CKPT))
    p.add_argument("--gpt-ckpt", default=None)
    p.add_argument("--vq-ckpt", default=None)
    p.add_argument("--image-size", type=int, default=384, choices=[256, 384, 512])
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--methods", default="vanilla,zipar16,zipar14,zipar12")
    p.add_argument("--batch-sizes", default="1")
    p.add_argument("--n-warmup", type=int, default=1)
    p.add_argument("--n-runs", type=int, default=5)
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="free-form label stored with each record")
    p.add_argument("--out", default=None, help="jsonl file (default results/latency_<host>.jsonl)")
    p.add_argument("--save-samples", default=None, help="dir to save one image grid per config")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = C.pick_device(args.device)
    env = C.env_info(device)
    out = args.out or str(C.CODE_ROOT / "results" / f"latency_{env['host'].split('.')[0]}.jsonl")
    print(f"device={device} ({env.get('device_name')})  torch={env['torch']}  -> {out}", flush=True)

    vq = C.load_vq(device)
    gpt = C.load_gpt(device, args.gpt_model, args.gpt_ckpt, args.image_size, precision=args.precision)
    tracker = C.StepTracker(gpt, device)

    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        for m in args.methods.split(","):
            kind, window, kv = C.parse_method(m)
            rec = bench_one(args, device, gpt, vq, tracker, kind, window, kv, bs, env)
            C.append_jsonl(out, rec)
            if rec["status"] == "ok":
                ref = rec.get("paper_ref")
                ref_s = f"  [paper: {ref['steps']} steps, {ref['latency_s']:.2f}s]" if ref else ""
                print(f"{args.gpt_model} {rec['method']:>8} bs={bs:<3} steps={rec['forward_passes']:<4} "
                      f"ar={rec['ar_latency_s']['mean']:.3f}±{rec['ar_latency_s']['std']:.3f}s "
                      f"dec={rec['decode_latency_s']['mean']:.3f}s  {rec['images_per_s']:.3f} img/s  "
                      f"peak={rec['peak_mem_gb']:.2f}GB kv={rec['kv_cache_gb']:.3f}GB{ref_s}", flush=True)
            else:
                print(f"{args.gpt_model} {rec['method']:>8} bs={bs:<3} OOM", flush=True)


if __name__ == "__main__":
    main()
