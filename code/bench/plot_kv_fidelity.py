"""Figures for the KV-eviction fidelity results (results/kv_fidelity_<model>.{jsonl,npz})."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

SERIES = {"window": "#2a78d6", "streaming": "#eb6834", "h2o": "#1baf7a"}   # categorical slots 1-3
LABEL = {"window": "Sliding window", "streaming": "StreamingLLM (4 sinks)", "h2o": "H2O"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list("seq", ["#f2f6fc", "#9cc0ee", "#2a78d6", "#0f3d7a"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK})


def main(jsonl, npz, outdir):
    recs = [json.loads(l) for l in open(jsonl)]
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # 1) KL vs cache budget, one line per policy
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for pol, color in SERIES.items():
        rs = sorted([r for r in recs if r["kv_cfg"]["policy"] == pol], key=lambda r: r["kv_fraction"])
        x = [100 * r["kv_fraction"] for r in rs]; y = [r["kl_mean"] for r in rs]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=LABEL[pol], zorder=3)
        ax.annotate(LABEL[pol], (x[0], y[0]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", color=INK2, fontsize=9)
    ax.set_xlim(-12, 48); ax.set_ylim(0, None)
    ax.set_xticks([11.1, 22.2, 44.4], ["11%\n(64 tok)", "22%\n(128 tok)", "44%\n(256 tok)"])
    ax.set_xlabel("KV cache kept per layer (% of 577 tokens)")
    ax.set_ylabel("KL(full ‖ budget), nats / token")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("LlamaGen-XL: distribution shift from KV eviction (32 images, cfg 2.0)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(outdir / "kv_fidelity_kl_vs_budget.png", dpi=200); plt.close(fig)

    # 2) where it hurts: 24x24 KL maps at budget 128, shared scale
    d = np.load(npz); names = list(d["names"]); kl = d["kl"]
    pick = ["window128", "streaming128", "h2o128"]
    vmax = max(kl[names.index(n)].max() for n in pick)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), constrained_layout=True)
    for ax, n in zip(axes, pick):
        im = ax.imshow(kl[names.index(n)], cmap=BLUES, vmin=0, vmax=vmax, interpolation="nearest")
        pol = n.rstrip("0123456789")
        ax.set_title(f"{LABEL[pol]}  (mean {kl[names.index(n)].mean():.3f})", fontsize=9.5, loc="left")
        ax.set_xticks([0, 23], ["col 0", "23"]); ax.set_yticks([0, 23], ["row 0", "23"])
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("KL, nats / token", color=INK2); cb.outline.set_visible(False)
    fig.suptitle("Per-position KL on the 24×24 token grid, budget 128 tokens (22%)", fontsize=10, x=0.01, ha="left")
    fig.savefig(outdir / "kv_fidelity_maps_b128.png", dpi=200); plt.close(fig)


def spatial(base_jsonl, spatial_jsonl, outdir):
    """KL vs budget: Week-2 baselines plus the Week-3 geometry-only Spatial-KV variants."""
    recs = [json.loads(l) for l in open(base_jsonl)] + [json.loads(l) for l in open(spatial_jsonl)]
    series = [("window", None, SERIES["window"], "Sliding window", "-"),
              ("streaming", None, SERIES["streaming"], "StreamingLLM (4 sinks)", "-"),
              ("h2o", None, SERIES["h2o"], "H2O", "-"),
              ("spatial", False, "#7a4fd6", "Spatial: d to current target", "-"),
              ("spatial", True, "#7a4fd6", "Spatial-f: d to future front (= StreamingLLM)", ":")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for pol, fut, color, label, ls in series:
        rs = [r for r in recs if r["kv_cfg"]["policy"] == pol and r["kv_cfg"].get("n_sink", 4) == 4
              and (fut is None or r["kv_cfg"].get("future", False) == fut)]
        rs = sorted({r["kv"]: r for r in rs}.values(), key=lambda r: r["kv_fraction"])
        x = [100 * r["kv_fraction"] for r in rs]; y = [r["kl_mean"] for r in rs]
        ax.plot(x, y, color=color, lw=2, ls=ls, marker="o", ms=7, mec=SURF, mew=1.5, label=label, zorder=3)
    ax.set_ylim(0, None)
    ax.set_xticks([11.1, 22.2, 44.4], ["11%\n(64 tok)", "22%\n(128 tok)", "44%\n(256 tok)"])
    ax.set_xlabel("KV cache kept per layer (% of 577 tokens)")
    ax.set_ylabel("KL(full ‖ budget), nats / token")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.set_title("Geometry-only Spatial-KV vs baselines (LlamaGen-XL, raster order)",
                 fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(Path(outdir) / "kv_fidelity_spatial_kl_vs_budget.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "spatial":
        spatial(*sys.argv[2:5])
    else:
        main(*sys.argv[1:4])
