"""RQ3 figure: speed vs quality of ZipAR window x KV cache, at one fixed batch size.

x = AR images/s at --batch (latency records, latest per method, one --tag), y = FID-10k (seeds averaged).
One line per cache, through vanilla -> ZipAR-16 -> 12 -> 8; the grey band is vanilla's FID seed range.

  python bench/plot_rq3.py --out ../docs/Reports/figures/rq3_speed_quality_bs64.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pareto import load_fid

# categorical slots 1-4 of the reference palette (validated: CVD dE >= 9.1); fixed order, one per cache
CACHES = [("masked", "Full cache (masked)", "#2a78d6", "o"),
          ("spatial256fa1000", "Spatial-KV 256 (44%)", "#eb6834", "s"),
          ("spatial128fa1000", "Spatial-KV 128 (22%)", "#1baf7a", "D"),
          ("streaming128", "StreamingLLM 128 (22%)", "#eda100", "^")]
DECODERS = ["vanilla", "zipar16", "zipar12", "zipar8"]
INK, MUTED, GRID = "#1b1b1f", "#5f6168", "#e6e6e6"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fid-dir", default="results/bv-server")
    p.add_argument("--latency", default="results/bv-server/latency_bv-ai-server.jsonl")
    p.add_argument("--tag", default="bv-ai-server-rq3-cap24")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    fid = {m: sum(r["FID"] for r in v) / len(v) for m, v in load_fid([args.fid_dir], "GPT-XL", "2.0", 10000).items()}
    vfid = [r["FID"] for r in load_fid([args.fid_dir], "GPT-XL", "2.0", 10000)["vanilla"]]
    speed = {}
    for line in open(args.latency):
        r = json.loads(line)
        if r.get("tag") == args.tag and r.get("status") == "ok" and r["batch_size"] == args.batch:
            speed[r["method"]] = r["ar_images_per_s"]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    ax.axhspan(min(vfid), max(vfid), color="#d6d6d6", alpha=0.55, lw=0, zorder=0)
    for key, label, color, marker in CACHES:
        pts = []
        for d in DECODERS:
            m = "vanilla" if (d == "vanilla" and key == "masked") else f"{d}@{key}"
            if m in speed and m in fid:
                pts.append((speed[m], fid[m], d))
        if not pts:
            continue
        xs, ys, ds = zip(*pts)
        ax.plot(xs, ys, color=color, lw=2, zorder=2)
        ax.scatter(xs, ys, s=46, marker=marker, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label)
        ax.annotate(label.split(" (")[0], (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
        if key == "spatial128fa1000":   # window labels once, on the line the slide highlights
            for i, (x, y, d) in enumerate(pts):
                last = i == len(pts) - 1
                ax.annotate(d.replace("zipar", "w").replace("vanilla", "raster"), (x, y),
                            xytext=(-9, 0) if last else (0, -12), textcoords="offset points", fontsize=7,
                            color=MUTED, ha="right" if last else "center", va="center" if last else "baseline")
    ax.set_xlim(0, max(speed.values()) * 1.32)
    ax.text(ax.get_xlim()[1] * 0.99, min(vfid) + 0.004, f"vanilla FID, {len(vfid)} seeds", fontsize=8,
            color=MUTED, ha="right", va="bottom")
    ax.set_xlabel(f"AR images/s at batch {args.batch} (LlamaGen-XL, RTX PRO 6000)", color=INK)
    ax.set_ylabel("FID-10k (lower is better)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c7c5")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
