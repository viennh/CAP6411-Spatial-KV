"""COCO-2017 val -> the prompt list and the FID reference set for the text-to-image comparison.

One caption per image (the annotation with the lowest id), images in id order, the first --n of them.
Reference images are center-cropped to a square and resized to --size (bicubic), the same size the
samples are scored at.

  python bench/coco_prep.py --coco data/coco --n 5000 --size 256
  -> data/coco/captions_val2017_n5000.json, data/coco/ref_val2017_n5000_256/<image_id>.png
"""
import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", default="data/coco", help="holds val2017/ and annotations/captions_val2017.json")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()

    root = Path(args.coco)
    ann = json.loads((root / "annotations" / "captions_val2017.json").read_text())
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    first = {}
    for a in sorted(ann["annotations"], key=lambda a: a["id"]):
        first.setdefault(a["image_id"], a["caption"].strip())
    ids = sorted(first)[:args.n]
    assert len(ids) == args.n, f"only {len(ids)} captioned images"
    items = [{"image_id": i, "file": files[i], "caption": first[i]} for i in ids]
    out = root / f"captions_val2017_n{args.n}.json"
    out.write_text(json.dumps(items, indent=1))
    print(f"saved {out} ({len(items)} captions)")

    ref = root / f"ref_val2017_n{args.n}_{args.size}"
    ref.mkdir(exist_ok=True)
    for it in tqdm(items, desc="reference"):
        dst = ref / f"{it['image_id']:012d}.png"
        if dst.exists():
            continue
        im = Image.open(root / "val2017" / it["file"]).convert("RGB")
        s = min(im.size)
        l, t = (im.width - s) // 2, (im.height - s) // 2
        im.crop((l, t, l + s, t + s)).resize((args.size, args.size), Image.BICUBIC).save(dst)
    print(f"reference images in {ref}")


if __name__ == "__main__":
    main()
