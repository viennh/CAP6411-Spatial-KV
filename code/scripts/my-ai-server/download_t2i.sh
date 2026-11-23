#!/usr/bin/env bash
# bv-ai-server: everything the text-to-image comparison needs, downloaded once.
#   pretrained_models/t2i_XL_stage2_512.pt, vq_ds16_t2i.pt   LlamaGen T2I-XL (512 px) and its VQ tokenizer
#   pretrained_models/t5-ckpt/flan-t5-xl/                    caption encoder (language/README.md)
#   FLUX.1 [schnell] (diffusers format, ~33 GB)              into the Hugging Face cache (HF_HOME)
#   data/coco/{val2017,annotations}                          COCO-2017 val images (~0.8 GB) and captions
# then bench/coco_prep.py writes the 5k prompt list and the 256 px reference set.
#
# Usage: INSTALL_DEPS=1 bash scripts/my-ai-server/download_t2i.sh        (SKIP_FLUX=1 to leave FLUX out)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
load_env_file
resolve_paths
activate_python_env
install_deps
install_t2i_deps

PM="${SKV_CODE_ROOT}/pretrained_models"
mkdir -p "${PM}/t5-ckpt"
hf download peizesun/llamagen_t2i t2i_XL_stage2_512.pt vq_ds16_t2i.pt --local-dir "${PM}"
# hf takes one pattern per --include/--exclude: extra patterns after one flag are read as file names
hf download google/flan-t5-xl --include "*.json" --include "spiece.model" --include "*.safetensors" \
  --local-dir "${PM}/t5-ckpt/flan-t5-xl"
if [[ "${SKIP_FLUX:-0}" != "1" ]]; then
  # diffusers layout only; the single-file flux1-schnell.safetensors would double the download
  hf download black-forest-labs/FLUX.1-schnell --exclude "flux1-schnell.safetensors" --exclude "*.gguf"
fi

COCO="${SKV_CODE_ROOT}/data/coco"
mkdir -p "${COCO}"
cd "${COCO}"
[[ -d val2017 ]] || { curl -L -O http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip && rm val2017.zip; }
[[ -f annotations/captions_val2017.json ]] || { curl -L -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  && unzip -q annotations_trainval2017.zip annotations/captions_val2017.json && rm annotations_trainval2017.zip; }
cd "${SKV_CODE_ROOT}"
python3 bench/coco_prep.py --coco "${COCO}" --n "${N:-5000}" --size 256

# what landed (sizes): T2I-XL ~3 GB, VQ ~0.3 GB, flan-t5-xl ~11 GB of safetensors
ls -lh "${PM}"/t2i_XL_stage2_512.pt "${PM}"/vq_ds16_t2i.pt
du -sh "${PM}/t5-ckpt/flan-t5-xl"; ls "${PM}/t5-ckpt/flan-t5-xl"
echo "=== download_t2i done: $(date) ==="
