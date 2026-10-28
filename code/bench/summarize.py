"""Turn latency jsonl files into a markdown table (and optional CSV).

  python bench/summarize.py results/latency_*.jsonl
  python bench/summarize.py results/*.jsonl --csv results/latency_summary.csv

Speedup is relative to vanilla on the same device / model / batch size / tag.
When a config was run more than once, the latest record wins.
ar_peak_gb is the generation-only peak (records from before Oct 28 have only peak_gb, which includes
the VQ decode); max-batch runs (--batch-sizes max) are flagged in the max_batch column.
"""
import argparse
import csv
import json


def load(paths):
    latest = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                key = (r["env"].get("device_name"), r["env"]["host"], r["gpt_model"], r["image_size"],
                       r["batch_size"], r["method"], r.get("tag", ""))
                latest[key] = r
    return list(latest.values())


def rows(records):
    base = {}
    for r in records:
        if r["method"] == "vanilla" and r["status"] == "ok":
            base[(r["env"].get("device_name"), r["gpt_model"], r["image_size"], r["batch_size"], r.get("tag", ""))] = r
    out = []
    for r in sorted(records, key=lambda r: (r["env"].get("device_name") or "", r["gpt_model"], r["batch_size"],
                                            r["kind"] != "vanilla", -r["window"])):
        row = {"device": r["env"].get("device_name"), "model": r["gpt_model"], "bs": r["batch_size"], "method": r["method"]}
        if r["status"] != "ok":
            out.append({**row, "status": r["status"]})
            continue
        b = base.get((row["device"], r["gpt_model"], r["image_size"], r["batch_size"], r.get("tag", "")))
        ar = r["ar_latency_s"]
        ref = r.get("paper_ref") or {}
        out.append({
            **row, "status": "ok",
            "steps": round(r["forward_passes"], 1),
            "ar_s": round(ar["mean"], 3), "ar_std": round(ar["std"], 3),
            "decode_s": round(r["decode_latency_s"]["mean"], 3),
            "img_per_s": round(r["images_per_s"], 3),
            "ms_per_step": round(r["ms_per_step"], 2),
            "speedup": round(b["ar_latency_s"]["mean"] / ar["mean"], 2) if b else None,
            "step_reduction": f"{100 * (1 - r['forward_passes'] / b['forward_passes']):.1f}%" if b else None,
            "ar_img_per_s": round(r["ar_images_per_s"], 3),
            "peak_gb": round(r["peak_mem_gb"], 2), "kv_gb": round(r["kv_cache_gb"], 3),
            "ar_peak_gb": round(r["ar_peak_mem_gb"], 2) if "ar_peak_mem_gb" in r else None,
            "mem_cap_gb": r.get("mem_cap_gb"),
            "max_batch": "yes" if "max_batch" in r else None,
            "paper_steps": ref.get("steps"), "paper_s": ref.get("latency_s"),
            "paper_speedup": None,
        })
    # paper speedup = paper vanilla latency / paper method latency
    for row in out:
        if row.get("paper_s"):
            van = next((x for x in out if x["model"] == row["model"] and x["method"] == "vanilla"
                        and x["device"] == row["device"] and x["bs"] == row["bs"] and x.get("paper_s")), None)
            if van:
                row["paper_speedup"] = round(van["paper_s"] / row["paper_s"], 2)
    return out


def to_markdown(table):
    cols = ["device", "model", "bs", "method", "steps", "paper_steps", "ar_s", "ar_std", "speedup", "paper_speedup",
            "step_reduction", "ms_per_step", "decode_s", "img_per_s", "ar_img_per_s", "ar_peak_gb", "peak_gb", "kv_gb",
            "mem_cap_gb", "max_batch", "paper_s"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c, r.get("status", ""))) for c in cols) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--csv", default=None)
    args = p.parse_args()
    table = rows(load(args.files))
    print(to_markdown(table))
    if args.csv:
        keys = sorted({k for r in table for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
