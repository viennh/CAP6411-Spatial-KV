"""COCO caption -> image samples for FID / CLIP score (single GPU, shardable, resumable).

Sample k is generated from caption k of the prompt list (coco_prep.py). Each batch is seeded by its index,
so the output does not depend on how the work is split across shards. Images are saved at
--image-size-eval (bicubic), the size coco_eval.py scores at.

  python bench/sample_coco.py --method zipar16@masked --out-dir samples/coco_zipar16@masked_n5000
  python bench/sample_coco.py --method flux4 --batch-size 8 --out-dir samples/coco_flux4_n5000
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import common as C
import t2i as T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="vanilla", help="AR method (vanilla, zipar16@masked, ...) or flux<steps>")
    p.add_argument("--captions", default=str(C.CODE_ROOT / "data" / "coco" / "captions_val2017_n5000.json"))
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--image-size-eval", type=int, default=256)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--cfg-scale", type=float, default=7.5)
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = C.pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = T.load_captions(args.captions, args.num_samples)
    assert len(items) == args.num_samples, f"{args.captions} has only {len(items)} captions"

    meta = out_dir / "config.json"
    if not meta.exists():
        meta.write_text(json.dumps({**vars(args), "env": C.env_info(device)}, indent=2))

    n_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
    mine = [b for b in range(n_batches) if b % args.num_shards == args.shard_id]
    todo = [b for b in mine if not all((out_dir / f"{k:06d}.png").exists()
                                       for k in range(b * args.batch_size, min((b + 1) * args.batch_size, args.num_samples)))]
    if not todo:
        print("all samples of this shard exist")
        return
    gen = T.Generator(args.method, device, args.precision, args.image_size, args.cfg_scale, args.top_k,
                      args.temperature)
    for b in tqdm(todo, desc=f"shard {args.shard_id}/{args.num_shards}"):
        idx = list(range(b * args.batch_size, min((b + 1) * args.batch_size, args.num_samples)))
        images = gen.generate([items[k]["caption"] for k in idx], seed=args.seed * 1_000_003 + b)
        if args.image_size_eval != args.image_size:
            images = F.interpolate(images.float(), size=(args.image_size_eval,) * 2, mode="bicubic")
        for k, img in zip(idx, C.to_uint8(images)):
            Image.fromarray(img).save(out_dir / f"{k:06d}.png")


if __name__ == "__main__":
    main()
