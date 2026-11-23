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
  # largest batch that fits a memory cap, per method (what a smaller KV cache buys)
  python bench/latency.py --methods vanilla,vanilla@streaming128 --batch-sizes 1,64,max --mem-cap-gb 24

Memory: ar_peak_mem_gb is the allocator peak during token generation only (weights + KV cache +
activations); the VQ decode is measured separately (decode_peak_mem_gb), after the KV cache is freed and,
above --decode-chunk images, in chunks, so it never sets the batch limit. peak_mem_gb (max of both) is
kept for older records, whose peak included the decode. Records before Oct 30 decoded with the cache still
allocated: under a memory cap they could OOM in the decode even though generation fit.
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


def decode_chunked(vq, tokens, image_size, chunk):
    if chunk <= 0 or tokens.shape[0] <= chunk:
        return C.decode_tokens(vq, tokens, image_size)
    # Keep only the first chunk, on the CPU: the images are not used beyond the optional sample grid. On Nov 2
    # every budgeted max-batch search (batches 144-440) hit OOM here, not in generation: the same 4.50 GiB request
    # with 20.6 GB in use at every batch size, i.e. the second full chunk while the first chunk's output and its
    # cached blocks were still held. Release each chunk before the next.
    first = None
    for i in range(0, tokens.shape[0], chunk):
        out = C.decode_tokens(vq, tokens[i:i + chunk], image_size)
        if first is None:
            first = out.cpu()
        del out
        C.empty_cache(tokens.device)
    return first


def bench_one(args, device, gpt, vq, tracker, kind, window, kv, bs, env, n_warmup=None, n_runs=None):
    n_warmup = args.n_warmup if n_warmup is None else n_warmup
    n_runs = args.n_runs if n_runs is None else n_runs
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
        "n_warmup": n_warmup, "n_runs": n_runs, "seed": args.seed,
        "mem_cap_gb": args.mem_cap_gb, "tag": args.tag, "env": env,
    }
    try:
        for i in range(n_warmup):
            torch.manual_seed(args.seed + 10_000 + i)
            C.generate_tokens(gpt, labels, kind, window, **gen_kw)

        ar_s, dec_s, steps, qtok, ar_peaks, ar_reserved, dec_peaks = [], [], [], [], [], [], []
        images = None
        C.free_kv_cache(gpt)
        C.empty_cache(device)
        static = C.allocated_memory(device)   # weights (GPT + VQ) and anything else resident
        for i in range(n_runs):
            torch.manual_seed(args.seed + i)
            images = None                     # don't carry the last run's images into this run's peak
            C.free_kv_cache(gpt)              # nor its KV cache (setup_caches allocates a new one)
            C.empty_cache(device)
            C.reset_peak_memory(device)
            tracker.reset()
            with C.Timer(device) as t_ar:
                tokens = C.generate_tokens(gpt, labels, kind, window, **gen_kw)
            ar_peaks.append(C.peak_memory(device, tracker))
            ar_reserved.append(C.peak_reserved(device, tracker))
            kv_bytes = C.kv_cache_bytes(gpt)
            C.free_kv_cache(gpt)              # the decode needs no cache; don't let it set the batch limit
            C.empty_cache(device)
            C.reset_peak_memory(device)
            with C.Timer(device) as t_dec:
                images = decode_chunked(vq, tokens, args.image_size, args.decode_chunk)
            dec_peaks.append(C.peak_memory(device))
            ar_s.append(t_ar.elapsed)
            dec_s.append(t_dec.elapsed)
            steps.append(tracker.steps)
            qtok.append(tracker.query_tokens)
            if args.verbose:
                print(f"  run {i}: ar {t_ar.elapsed:.3f}s  decode {t_dec.elapsed:.3f}s  steps {tracker.steps}", flush=True)

        total_s = [a + d for a, d in zip(ar_s, dec_s)]
        record.update(
            status="ok",
            ar_latency_s=summarize(ar_s), decode_latency_s=summarize(dec_s), total_latency_s=summarize(total_s),
            ar_latency_runs=ar_s, decode_latency_runs=dec_s,
            images_per_s=bs / statistics.fmean(total_s),
            ar_images_per_s=bs / statistics.fmean(ar_s),
            # SJD is stochastic, so steps vary run to run: report the mean and keep every run
            forward_passes=statistics.fmean(steps), forward_passes_runs=steps,
            forward_passes_all_equal=len(set(steps)) == 1,
            tokens_per_forward=gpt.block_size / statistics.fmean(steps),
            query_tokens_per_image=qtok[0],  # sequence-dim tokens summed over passes (prefill + decode)
            ms_per_step=1000 * statistics.fmean(ar_s) / statistics.fmean(steps),
            ar_peak_mem_gb=max(ar_peaks) / 2**30,
            ar_reserved_gb=max(ar_reserved) / 2**30,     # allocated + fragmentation; what the cap limits
            decode_peak_mem_gb=max(dec_peaks) / 2**30,
            peak_mem_gb=max(ar_peaks + dec_peaks) / 2**30,
            static_mem_gb=static / 2**30,
            ar_work_mem_gb=(max(ar_peaks) - static) / 2**30,   # KV cache + activations of generation
            kv_cache_gb=kv_bytes / 2**30,
            weights_gb=sum(p.numel() * p.element_size() for p in gpt.parameters()) / 2**30,
        )
        ref = C.PAPER_REF.get((args.gpt_model, name)) if bs == 1 and args.image_size == 384 else None
        if ref:
            record["paper_ref"] = ref
        if args.save_samples:
            from torchvision.utils import save_image
            out = Path(args.save_samples) / f"{args.gpt_model}_{name}_bs{bs}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            save_image(images[:64].float().cpu(), out, nrow=min(bs, 8), normalize=True, value_range=(-1, 1))
    except Exception as e:  # keep sweeping past OOM at large batch
        if not C.is_oom(e):
            raise
        record.update(status="oom", error=str(e).splitlines()[0][:300])
    finally:
        C.free_kv_cache(gpt)
        C.empty_cache(device)
    return record


def find_max_batch(args, device, gpt, vq, tracker, kind, window, kv, env, cap_bytes):
    """Largest batch whose AR stage fits cap_bytes. Memory is linear in batch (KV cache and activations
    both scale with it), so two single-run probes give peak(bs) = a + b * bs; the prediction is then
    confirmed by the timed run itself, backing off 10% on OOM."""
    probes = []
    for bs in args.probe_batch_sizes:
        rec = bench_one(args, device, gpt, vq, tracker, kind, window, kv, bs, env, n_warmup=0, n_runs=1)
        if rec["status"] != "ok":
            return None, {"probes": probes, "error": f"probe at batch {bs} failed: {rec['status']}"}
        probes.append({"bs": bs, "ar_peak_gb": rec["ar_peak_mem_gb"], "ar_reserved_gb": rec["ar_reserved_gb"],
                       "ar_s": rec["ar_latency_s"]["mean"]})
    # Fit on reserved, not allocated, memory: the cap limits what the allocator reserves. On Oct 30 an
    # allocated-memory fit predicted batches 225-430 for every budgeted cache, and all of them hit OOM.
    (b0, p0), (b1, p1) = [(p["bs"], p["ar_reserved_gb"] * 2**30) for p in probes[:2]]
    slope = (p1 - p0) / (b1 - b0)
    intercept = p0 - slope * b0
    pred = int((args.max_batch_safety * cap_bytes - intercept) // slope)
    bs = max(args.max_batch_multiple, pred // args.max_batch_multiple * args.max_batch_multiple)
    if args.max_batch_limit:
        bs = min(bs, args.max_batch_limit)
    info = {"probes": probes, "per_image_gb": slope / 2**30, "intercept_gb": intercept / 2**30,
            "cap_gb": cap_bytes / 2**30, "predicted": pred, "limit": args.max_batch_limit}
    print(f"  max-batch fit: {slope / 2**20:.1f} MB/image + {intercept / 2**30:.2f} GB -> "
          f"predicted {pred}, trying {bs}", flush=True)
    for _ in range(4):
        rec = bench_one(args, device, gpt, vq, tracker, kind, window, kv, bs, env)
        if rec["status"] == "ok":
            rec["max_batch"] = {**info, "found": bs}
            return rec, info
        print(f"  batch {bs}: OOM, backing off ({rec.get('error', '')[:200]})", flush=True)
        info.setdefault("ooms", []).append({"bs": bs, "error": rec.get("error")})
        bs = max(args.max_batch_multiple, int(bs * 0.9) // args.max_batch_multiple * args.max_batch_multiple)
    return None, {**info, "error": "OOM after 4 back-offs"}


def report(args, rec, bs):
    if rec["status"] == "ok":
        ref = rec.get("paper_ref")
        ref_s = f"  [paper: {ref['steps']} steps, {ref['latency_s']:.2f}s]" if ref else ""
        print(f"{args.gpt_model} {rec['method']:>8} bs={bs:<3} steps={rec['forward_passes']:<6.1f} "
              f"ar={rec['ar_latency_s']['mean']:.3f}±{rec['ar_latency_s']['std']:.3f}s "
              f"dec={rec['decode_latency_s']['mean']:.3f}s  {rec['ar_images_per_s']:.3f} img/s (AR)  "
              f"ar_peak={rec['ar_peak_mem_gb']:.2f}GB kv={rec['kv_cache_gb']:.3f}GB{ref_s}", flush=True)
    else:
        print(f"{args.gpt_model} {rec['method']:>8} bs={bs:<3} OOM", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt-model", default="GPT-XL", choices=list(C.DEFAULT_CKPT))
    p.add_argument("--gpt-ckpt", default=None)
    p.add_argument("--vq-ckpt", default=None)
    p.add_argument("--image-size", type=int, default=384, choices=[256, 384, 512])
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--methods", default="vanilla,zipar16,zipar14,zipar12")
    p.add_argument("--batch-sizes", default="1", help="comma list; 'max' = largest batch under --mem-cap-gb")
    p.add_argument("--mem-cap-gb", type=float, default=None,
                   help="cap this process's GPU memory (CUDA/MPS), e.g. 24 to emulate a 24 GB card")
    p.add_argument("--probe-batch-sizes", default="8,32", help="'max': the two batches used to fit memory per image")
    p.add_argument("--max-batch-safety", type=float, default=0.95, help="'max': fraction of the cap to aim for")
    p.add_argument("--max-batch-multiple", type=int, default=8, help="'max': round the batch down to a multiple of this")
    p.add_argument("--max-batch-limit", type=int, default=0, help="'max': never go above this batch (0 = no limit)")
    p.add_argument("--decode-chunk", type=int, default=32, help="VQ-decode at most this many images at once")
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
    args.probe_batch_sizes = [int(b) for b in args.probe_batch_sizes.split(",")]
    cap_bytes = C.set_memory_cap(device, args.mem_cap_gb)
    env = C.env_info(device)
    out = args.out or str(C.CODE_ROOT / "results" / f"latency_{env['host'].split('.')[0]}.jsonl")
    print(f"device={device} ({env.get('device_name')})  torch={env['torch']}  -> {out}", flush=True)

    vq = C.load_vq(device)
    gpt = C.load_gpt(device, args.gpt_model, args.gpt_ckpt, args.image_size, precision=args.precision)
    tracker = C.StepTracker(gpt, device)

    for bs in args.batch_sizes.split(","):
        for m in args.methods.split(","):
            kind, window, kv = C.parse_method(m)
            if bs.strip() == "max":
                rec, info = find_max_batch(args, device, gpt, vq, tracker, kind, window, kv, env, cap_bytes)
                if rec is None:
                    print(f"{args.gpt_model} {m:>8} bs=max FAILED: {info.get('error')}", flush=True)
                    # keep the failure (probes, fit, each OOM message) so it can be diagnosed later
                    C.append_jsonl(out, {"method": m, "kind": kind, "window": window, "gpt_model": args.gpt_model,
                                         "image_size": args.image_size, "batch_size": 0,   # 0 = 'max', not found
                                         "status": "max_failed", "max_batch_search": info,
                                         "mem_cap_gb": args.mem_cap_gb, "tag": args.tag, "env": env})
                    continue
            else:
                rec = bench_one(args, device, gpt, vq, tracker, kind, window, kv, int(bs), env)
            C.append_jsonl(out, rec)
            report(args, rec, rec["batch_size"])


if __name__ == "__main__":
    main()
