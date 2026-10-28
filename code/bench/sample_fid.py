"""Class-balanced ImageNet samples for FID/IS (single GPU, shardable, resumable).

Image k gets class k % 1000, so 10k samples = 10 per class. Each batch is seeded
by its index, so the output is identical however the work is split across shards.
Images are saved at --image-size-eval (bicubic resize, as in ZipAR's sampler).

  # one GPU, all samples
  python bench/sample_fid.py --method zipar16 --num-samples 10000 --out-dir samples/xl_zipar16
  # SLURM array: 4 shards, then pack the .npz for the ADM evaluator
  python bench/sample_fid.py ... --shard-id $SLURM_ARRAY_TASK_ID --num-shards 4
  python bench/sample_fid.py ... --pack-npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import common as C


def pack_npz(out_dir, num_samples):
    out_dir = Path(out_dir)
    missing = [k for k in range(num_samples) if not (out_dir / f"{k:06d}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} samples missing (first: {missing[:5]}); finish all shards first")
    arr = np.stack([np.asarray(Image.open(out_dir / f"{k:06d}.png").convert("RGB")) for k in tqdm(range(num_samples), desc="pack")])
    npz = out_dir.parent / f"{out_dir.name}.npz"  # not with_suffix: "cfg2.0_n10000" has a dot
    np.savez(npz, arr_0=arr)
    print(f"saved {npz} {arr.shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpt-model", default="GPT-XL", choices=list(C.DEFAULT_CKPT))
    p.add_argument("--gpt-ckpt", default=None)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--image-size-eval", type=int, default=256)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--method", default="vanilla", help="<decoder>[@<kv>], e.g. vanilla, zipar16, sjd16, vanilla@h2o128")
    p.add_argument("--num-samples", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pack-npz", action="store_true", help="only pack existing PNGs into <out-dir>.npz")
    args = p.parse_args()

    if args.pack_npz:
        return pack_npz(args.out_dir, args.num_samples)

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = C.pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind, window, kv = C.parse_method(args.method)

    meta = out_dir / "config.json"
    if not meta.exists():
        meta.write_text(json.dumps({**vars(args), "env": C.env_info(device)}, indent=2))

    vq = C.load_vq(device)
    gpt = C.load_gpt(device, args.gpt_model, args.gpt_ckpt, args.image_size, precision=args.precision)

    n_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    mine = [b for b in range(n_batches) if b % args.num_shards == args.shard_id]
    for b in tqdm(mine, desc=f"shard {args.shard_id}/{args.num_shards}"):
        idx = list(range(b * args.batch_size, min((b + 1) * args.batch_size, args.num_samples)))
        if all((out_dir / f"{k:06d}.png").exists() for k in idx):
            continue
        torch.manual_seed(args.seed * 1_000_003 + b)
        labels = torch.tensor([k % 1000 for k in idx], device=device)
        tokens = C.generate_tokens(gpt, labels, kind, window, cfg_scale=args.cfg_scale, kv=kv,
                                   temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        images = C.decode_tokens(vq, tokens, args.image_size)
        if args.image_size_eval != args.image_size:
            images = F.interpolate(images.float(), size=(args.image_size_eval,) * 2, mode="bicubic")
        for k, img in zip(idx, C.to_uint8(images)):
            Image.fromarray(img).save(out_dir / f"{k:06d}.png")


if __name__ == "__main__":
    main()
