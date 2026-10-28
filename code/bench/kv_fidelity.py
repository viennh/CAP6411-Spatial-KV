"""Cheap quality proxy for KV-cache compression: how much does eviction change the model's
next-token distribution on the same token sequences?

Reference sequences are sampled with the chosen decoder (--decoder vanilla | zipar<w>) and the
official cache, recording every forward (bench/replay.py). The same forwards are then replayed
through a no-eviction cache and every budgeted cache in lockstep, so caches see identical inputs
in the decoder's own order (several rows in flight for ZipAR), and we record, for the CFG-combined
sampling distribution, relative to the no-eviction cache:

  kl        KL(p_full || p_budget) per token (nats); 0 = eviction changes nothing
  top1      agreement of argmax tokens
  dnll      NLL(token | budget) - NLL(token | full) for the reference token

Per-position KL maps (24x24) are saved to <out>.npz for spatial analysis (where eviction hurts).
This ranks policies/budgets in minutes; FID is still the final quality metric.

For ZipAR an extra row, 'official', compares the official cache (which also attends to unwritten
zero slots, F3) with the no-eviction cache. For vanilla the two are identical.

  python bench/kv_fidelity.py --gpt-model GPT-XL --kv window64,window128,streaming128,h2o128 --n-images 32
  python bench/kv_fidelity.py --decoder zipar16 --kv streaming128,spatial128,spatial128f
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import replay as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt-model", default="GPT-XL", choices=list(C.DEFAULT_CKPT))
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--precision", default="bf16")
    p.add_argument("--device", default="auto")
    p.add_argument("--decoder", default="vanilla", help="vanilla | zipar<w> (decoding order to replay)")
    p.add_argument("--kv", default="window64,window128,window256,streaming64,streaming128,streaming256,h2o64,h2o128,h2o256")
    p.add_argument("--n-images", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="jsonl (default results/kv_fidelity_<model>.jsonl); maps go to .npz")
    args = p.parse_args()

    torch.set_grad_enabled(False)
    device = C.pick_device(args.device)
    gpt = C.load_gpt(device, args.gpt_model, None, args.image_size, precision=args.precision)
    kind, window, _ = C.parse_method(args.decoder)
    dec_name = C.method_name(kind, window)
    kv_list = [C.parse_kv(s) for s in args.kv.split(",")]
    names = [kv.describe() for kv in kv_list]
    if kind != "vanilla":
        kv_list, names = [None] + kv_list, ["official"] + names
    grid = int(gpt.block_size ** 0.5)
    suffix = "" if kind == "vanilla" else f"_{dec_name}"
    out = Path(args.out or C.CODE_ROOT / "results" / f"kv_fidelity_{args.gpt_model}{suffix}.jsonl")

    K = len(kv_list)
    kl_map = np.zeros((K, gpt.block_size))
    top1_map = np.zeros((K, gpt.block_size))
    dnll_map = np.zeros((K, gpt.block_size))
    n_seen = 0
    g = torch.Generator().manual_seed(args.seed)
    for b in range(0, args.n_images, args.batch_size):
        bs = min(args.batch_size, args.n_images - b)
        labels = torch.randint(0, 1000, (bs,), generator=g).to(device)
        torch.manual_seed(args.seed + b)
        tokens, steps = R.record(gpt, labels, kind, window, cfg_scale=args.cfg_scale)
        n_fwd = len(steps)
        for tok_idx, outs in R.replay(gpt, steps, [C.KVConfig("full")] + kv_list, bs, args.cfg_scale, device):
            ref = outs[0]                                   # [B, n, V], no-eviction cache
            p_ref = ref.exp()
            ref_tok = tokens[:, tok_idx].unsqueeze(-1)      # [B, n, 1]
            ti = tok_idx.cpu().numpy()
            for k, lp in enumerate(outs[1:]):
                kl_map[k, ti] += (p_ref * (ref - lp)).sum(-1).sum(0).cpu().numpy()
                top1_map[k, ti] += (ref.argmax(-1) == lp.argmax(-1)).sum(0).cpu().numpy()
                dnll_map[k, ti] += (ref.gather(-1, ref_tok) - lp.gather(-1, ref_tok)).squeeze(-1).sum(0).cpu().numpy()
        del steps
        n_seen += bs
        C.free_kv_cache(gpt)
        print(f"{n_seen}/{args.n_images} images ({dec_name}: {n_fwd} forwards per image)", flush=True)

    kl_map, top1_map, dnll_map = kl_map / n_seen, top1_map / n_seen, dnll_map / n_seen
    env = C.env_info(device)
    for k, (name, kv) in enumerate(zip(names, kv_list)):
        rows = kl_map[k].reshape(grid, grid)
        official = kv is None
        rec = {
            "gpt_model": args.gpt_model, "decoder": dec_name, "forwards_per_image": n_fwd, "kv": name,
            "kv_cfg": {"policy": "official"} if official else vars(kv), "n_images": n_seen,
            "cfg_scale": args.cfg_scale, "seq_len": gpt.block_size,
            "kv_fraction": 1.0 if official or kv.policy in ("full", "masked") else kv.budget / (gpt.block_size + gpt.cls_token_num),
            "kl_mean": float(kl_map[k].mean()), "top1_agree": float(top1_map[k].mean()),
            "dnll_mean": float(dnll_map[k].mean()),
            "kl_by_row": rows.mean(1).round(5).tolist(), "kl_by_col": rows.mean(0).round(5).tolist(),
            "env": env,
        }
        C.append_jsonl(out, rec)
        print(f"{name:>14}  KV {100 * rec['kv_fraction']:5.1f}%  KL {rec['kl_mean']:.4f}  "
              f"top1 {100 * rec['top1_agree']:.1f}%  dNLL {rec['dnll_mean']:+.4f}", flush=True)
    np.savez(out.with_suffix(".npz"), names=np.array(names), kl=kl_map.reshape(K, grid, grid),
             top1=top1_map.reshape(K, grid, grid), dnll=dnll_map.reshape(K, grid, grid))


if __name__ == "__main__":
    main()
