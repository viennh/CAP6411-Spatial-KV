"""Score a COCO sample folder: FID against the COCO-2017 reference images, and CLIP score.

FID: clean-fid ("clean" mode: PIL resizing, Inception-v3) between the samples and the reference folder
from coco_prep.py. CLIP score: 100 * max(cos(image, caption), 0) with OpenCLIP ViT-L/14 (OpenAI weights),
averaged over samples; sample k is paired with caption k.

  python bench/coco_eval.py --samples samples/coco_vanilla_n5000 --out results/coco_GPT-XL-t2i_vanilla_n5000.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

import common as C
import t2i as T


@torch.no_grad()
def clip_score(sample_dir, captions, device, batch=64, model_name="ViT-L-14", pretrained="openai"):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    tok = open_clip.get_tokenizer(model_name)
    model.eval()
    scores = []
    for i in tqdm(range(0, len(captions), batch), desc="CLIP score"):
        caps = captions[i:i + batch]
        ims = torch.stack([preprocess(Image.open(Path(sample_dir) / f"{k:06d}.png").convert("RGB"))
                           for k in range(i, i + len(caps))]).to(device)
        fi = model.encode_image(ims).float()
        ft = model.encode_text(tok(caps).to(device)).float()
        cos = torch.nn.functional.cosine_similarity(fi, ft)
        scores.append((100 * cos.clamp(min=0)).cpu())
    return torch.cat(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True)
    p.add_argument("--captions", default=str(C.CODE_ROOT / "data" / "coco" / "captions_val2017_n5000.json"))
    p.add_argument("--ref", default=str(C.CODE_ROOT / "data" / "coco" / "ref_val2017_n5000_256"))
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--device", default="auto")
    p.add_argument("--clip-model", default="ViT-L-14")
    p.add_argument("--clip-pretrained", default="openai", help="'' = random weights (smoke tests only)")
    # clean-fid's loader workers can't be pickled under macOS's 'spawn' start method; Linux forks
    p.add_argument("--num-workers", type=int, default=0 if sys.platform == "darwin" else 4)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from cleanfid import fid
    device = C.pick_device(args.device)
    items = T.load_captions(args.captions, args.num_samples)
    missing = [k for k in range(args.num_samples) if not (Path(args.samples) / f"{k:06d}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} samples missing (first: {missing[:5]}); finish sampling first")

    fid_value = fid.compute_fid(args.samples, args.ref, mode="clean", device=device,
                                num_workers=args.num_workers, batch_size=64)
    clip = clip_score(args.samples, [it["caption"] for it in items], device, model_name=args.clip_model,
                      pretrained=args.clip_pretrained or None)
    res = {"samples": args.samples, "n": args.num_samples, "ref": args.ref, "fid_clean": float(fid_value),
           "clip_score": float(clip.mean()), "clip_score_std": float(clip.std()),
           "clip_model": f"{args.clip_model}/{args.clip_pretrained}", "env": C.env_info(device)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"FID {res['fid_clean']:.2f}  CLIP {res['clip_score']:.2f}  -> {args.out}")


if __name__ == "__main__":
    main()
