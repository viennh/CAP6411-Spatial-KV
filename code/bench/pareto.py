"""RQ3: join FID-10k scores and max-batch throughput per method into one speed / quality table and plot.

Quality: fid_<model>_<method>_cfg<cfg>_n<N>[_s<seed>].txt (ADM evaluator output); several seeds are averaged.
Speed:   latency records with a 'max_batch' entry (latency.py --batch-sizes max) under one memory cap, or with
         --batch N the records at that fixed batch size (optionally one --tag); the latest record per method
         wins. Batch-1 latency is shown too when a batch-1 record exists.
A method is Pareto-optimal if no other method has both a lower FID and a higher throughput.

  python bench/pareto.py --fid-dir results/bv-server --latency results/bv-server/latency_bv-ai-server.jsonl \\
      --mem-cap 24 --plot ../docs/Reports/figures/rq3_pareto.png
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def load_fid(dirs, model, cfg, n):
    pat = re.compile(rf"fid_{re.escape(model)}_(.+)_cfg{re.escape(cfg)}_n{n}(?:_s(\d+))?\.txt$")
    runs = defaultdict(list)
    for d in dict.fromkeys(Path(d).resolve() for d in dirs):   # one folder named twice is not two seeds
        for f in Path(d).glob("fid_*.txt"):
            m = pat.match(f.name)
            if not m:
                continue
            vals = dict(re.findall(r"^(Inception Score|FID|sFID|Precision|Recall): ([\d.]+)", f.read_text(), re.M))
            if "FID" in vals:
                runs[m.group(1)].append({k: float(v) for k, v in vals.items()} | {"file": str(f)})
    return runs


def load_latency(paths, model, cap, batch=None, tag=None):
    best, bs1 = {}, {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r.get("gpt_model") != model or r.get("status") != "ok" or (tag and r.get("tag") != tag):
                continue
            if batch and r["batch_size"] == batch:
                best[r["method"]] = r
            if batch:
                if r["batch_size"] == 1:
                    bs1[r["method"]] = r
            elif "max_batch" in r and (cap is None or r.get("mem_cap_gb") == cap):
                best[r["method"]] = r
            elif r["batch_size"] == 1:
                bs1[r["method"]] = r
    return best, bs1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fid-dir", nargs="+", default=["results", "results/bv-server"])
    p.add_argument("--latency", nargs="+", default=["results/bv-server/latency_bv-ai-server.jsonl"])
    p.add_argument("--model", default="GPT-XL")
    p.add_argument("--cfg", default="2.0")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--mem-cap", type=float, default=24, help="memory cap of the max-batch runs (GB)")
    p.add_argument("--batch", type=int, default=0, help="throughput at this fixed batch instead of max batch")
    p.add_argument("--tag", default=None, help="only latency records with this tag")
    p.add_argument("--plot", default=None)
    args = p.parse_args()

    fid = load_fid(args.fid_dir, args.model, args.cfg, args.n)
    fast, bs1 = load_latency(args.latency, args.model, args.mem_cap, args.batch, args.tag)
    base = fast.get("vanilla")
    rows = []
    for method in sorted(set(fid) | set(fast)):
        q, r = fid.get(method, []), fast.get(method)
        row = {"method": method, "seeds": len(q),
               "fid": statistics.fmean(x["FID"] for x in q) if q else None,
               "sfid": statistics.fmean(x["sFID"] for x in q) if q else None,
               "is": statistics.fmean(x["Inception Score"] for x in q) if q else None,
               "max_bs": r["batch_size"] if r else None,
               "img_s": r["ar_images_per_s"] if r else None,
               "ar_peak_gb": r.get("ar_peak_mem_gb") if r else None,
               "kv_gb": r["kv_cache_gb"] if r else None,
               "bs1_s": bs1[method]["ar_latency_s"]["mean"] if method in bs1 else None}
        row["speedup"] = row["img_s"] / base["ar_images_per_s"] if r and base else None
        rows.append(row)
    both = [r for r in rows if r["fid"] is not None and r["img_s"] is not None]
    for r in both:
        r["pareto"] = not any(o["fid"] < r["fid"] and o["img_s"] > r["img_s"] for o in both)

    fmt = lambda v, f: "–" if v is None else format(v, f)
    where = f"batch {args.batch}" if args.batch else f"the largest batch under {args.mem_cap:g} GB"
    print(f"Throughput: AR images/s at {where}")
    print("| Method | FID-10k (seeds) | sFID | IS | Batch | AR img/s | vs vanilla | AR peak GB | KV GB | Batch-1 AR s | Pareto |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["fid"] is None, r["fid"] or 0)):
        print(f"| {r['method']} | {fmt(r['fid'], '.2f')} ({r['seeds']}) | {fmt(r['sfid'], '.2f')} | {fmt(r['is'], '.1f')} | "
              f"{fmt(r['max_bs'], 'd')} | {fmt(r['img_s'], '.2f')} | {fmt(r['speedup'], '.2f') + '×' if r['speedup'] else '–'} | "
              f"{fmt(r['ar_peak_gb'], '.1f')} | {fmt(r['kv_gb'], '.2f')} | {fmt(r['bs1_s'], '.2f')} | "
              f"{'yes' if r.get('pareto') else ''} |")

    if args.plot and both:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for r in both:
            ax.scatter(r["img_s"], r["fid"], color="#2a6fdb" if r["pareto"] else "#9aa4b2", zorder=3)
            ax.annotate(r["method"], (r["img_s"], r["fid"]), textcoords="offset points", xytext=(5, 3), fontsize=7)
        front = sorted((r for r in both if r["pareto"]), key=lambda r: r["img_s"])
        ax.plot([r["img_s"] for r in front], [r["fid"] for r in front], color="#2a6fdb", lw=1, zorder=2)
        ax.set_xlabel(f"AR images/s at {where}")
        ax.set_ylabel("FID-10k (lower is better)")
        ax.set_title(f"{args.model}: speed vs quality (Pareto front in blue)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        print(f"plot: {args.plot}")


if __name__ == "__main__":
    main()
