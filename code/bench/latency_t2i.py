"""Latency / memory for text-to-image: LlamaGen T2I-XL (any AR method) vs FLUX.1 [schnell].

Same record format as latency.py, so summarize.py reads both. Prompts are the first captions of the COCO
list. Text encoding (T5 for LlamaGen; CLIP + T5 for FLUX) runs once, outside the timed region:
  ar_latency_s     = AR token generation, or FLUX's denoising loop (the part that scales with steps)
  decode_latency_s = VQ decode, or the FLUX VAE decode
forward_passes counts GPT forwards for AR methods and denoising steps for FLUX.
Memory: ar_peak_mem_gb covers generation only. The decode runs after the KV cache is freed, in chunks of
--decode-chunk images (decode_peak_mem_gb), so at large batch it cannot cause an OOM that generation would not
(as in latency.py; before Nov 2 an unchunked 512 px decode made zipar8@masked OOM at batch 128).

  python bench/latency_t2i.py --methods vanilla,zipar16,zipar16@masked,sjd16,flux4 --batch-sizes 1,8
"""
import argparse
import statistics

import torch

import common as C
import t2i as T
from latency import summarize


def decode_chunked(gen, out, chunk):
    """Decode in chunks of `chunk` images (both generators return batch-first tensors); keep only the first,
    on the CPU, and free the GPU between chunks."""
    if chunk <= 0 or out.shape[0] <= chunk:
        return gen.decode(out)
    first = None
    for i in range(0, out.shape[0], chunk):
        img = gen.decode(out[i:i + chunk])
        if first is None:
            first = img.cpu()
        del img
        C.empty_cache(gen.device)
    return first


def bench(args, gen, prompts, bs, env, tracker):
    method = gen.method
    rec = {"method": method, "kind": "flux" if gen.flux else gen.kind,
           "window": gen.steps if gen.flux else gen.window, "batch_size": bs,
           "kv": None if gen.flux or gen.kv is None else vars(gen.kv),
           "gpt_model": "FLUX.1-schnell" if gen.flux else "GPT-XL-t2i", "image_size": args.image_size,
           "precision": args.precision, "cfg_scale": None if gen.flux else args.cfg_scale,
           "top_k": None if gen.flux else args.top_k, "n_warmup": args.n_warmup, "n_runs": args.n_runs,
           "seed": args.seed, "task": "t2i", "tag": args.tag, "env": env}
    device = gen.device
    try:
        cond = gen.encode(prompts[:bs])
        for i in range(args.n_warmup):
            out = gen.tokens(cond, args.seed + 10_000 + i)
            if not gen.flux:
                C.free_kv_cache(gen.gpt)
            C.empty_cache(device)
            decode_chunked(gen, out, args.decode_chunk)
            del out
        ar_s, dec_s, steps, ar_peaks, dec_peaks, kv_bytes = [], [], [], [], [], 0
        static = C.allocated_memory(device)
        for i in range(args.n_runs):
            C.empty_cache(device)
            C.reset_peak_memory(device)
            if tracker:
                tracker.reset()
            with C.Timer(device) as t_ar:
                out = gen.tokens(cond, args.seed + i)
            ar_peaks.append(C.peak_memory(device, tracker))
            if not gen.flux:
                kv_bytes = C.kv_cache_bytes(gen.gpt)
                C.free_kv_cache(gen.gpt)      # the decode needs no cache
            C.empty_cache(device)
            C.reset_peak_memory(device)
            with C.Timer(device) as t_dec:
                decode_chunked(gen, out, args.decode_chunk)
            dec_peaks.append(C.peak_memory(device))
            ar_s.append(t_ar.elapsed)
            dec_s.append(t_dec.elapsed)
            steps.append(gen.steps if gen.flux else tracker.steps)
            del out
        total = [a + d for a, d in zip(ar_s, dec_s)]
        rec.update(
            status="ok", ar_latency_s=summarize(ar_s), decode_latency_s=summarize(dec_s),
            total_latency_s=summarize(total), ar_latency_runs=ar_s, decode_latency_runs=dec_s,
            images_per_s=bs / statistics.fmean(total), ar_images_per_s=bs / statistics.fmean(ar_s),
            forward_passes=statistics.fmean(steps), forward_passes_runs=steps,
            ms_per_step=1000 * statistics.fmean(ar_s) / statistics.fmean(steps),
            ar_peak_mem_gb=max(ar_peaks) / 2**30, decode_peak_mem_gb=max(dec_peaks) / 2**30,
            peak_mem_gb=max(ar_peaks + dec_peaks) / 2**30,
            static_mem_gb=static / 2**30, ar_work_mem_gb=(max(ar_peaks) - static) / 2**30,
            kv_cache_gb=kv_bytes / 2**30,
        )
    except Exception as e:
        if not C.is_oom(e):
            raise
        rec.update(status="oom", error=str(e).splitlines()[0][:300])
    finally:
        if not gen.flux:
            C.free_kv_cache(gen.gpt)
        C.empty_cache(device)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="vanilla,zipar16,zipar16@masked,sjd16,flux4")
    p.add_argument("--batch-sizes", default="1,8")
    p.add_argument("--captions", default=str(C.CODE_ROOT / "data" / "coco" / "captions_val2017_n5000.json"))
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--cfg-scale", type=float, default=7.5)
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--n-warmup", type=int, default=1)
    p.add_argument("--n-runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--decode-chunk", type=int, default=32, help="decode at most this many images at once")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = C.pick_device(args.device)
    env = C.env_info(device)
    out = args.out or str(C.CODE_ROOT / "results" / f"latency_t2i_{env['host'].split('.')[0]}.jsonl")
    bss = [int(b) for b in args.batch_sizes.split(",")]
    prompts = [it["caption"] for it in T.load_captions(args.captions, max(bss))]
    print(f"device={device} ({env.get('device_name')})  torch={env['torch']}  -> {out}", flush=True)

    # one model at a time: FLUX (~33 GB in bf16) and LlamaGen T2I + T5 are loaded per method
    for m in args.methods.split(","):
        gen = T.Generator(m, device, args.precision, args.image_size, args.cfg_scale, args.top_k)
        tracker = None if gen.flux else C.StepTracker(gen.gpt, device)
        for bs in bss:
            rec = bench(args, gen, prompts, bs, env, tracker)
            C.append_jsonl(out, rec)
            if rec["status"] == "ok":
                print(f"{rec['gpt_model']} {m:>16} bs={bs:<3} steps={rec['forward_passes']:<6.1f} "
                      f"ar={rec['ar_latency_s']['mean']:.3f}±{rec['ar_latency_s']['std']:.3f}s "
                      f"dec={rec['decode_latency_s']['mean']:.3f}s  {rec['images_per_s']:.3f} img/s  "
                      f"ar_peak={rec['ar_peak_mem_gb']:.2f}GB", flush=True)
            else:
                print(f"{m:>16} bs={bs:<3} OOM", flush=True)
        del gen, tracker
        C.empty_cache(device)


if __name__ == "__main__":
    main()
