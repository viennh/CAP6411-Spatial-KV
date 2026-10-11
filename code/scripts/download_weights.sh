#!/usr/bin/env bash
# LlamaGen class-conditional checkpoints + VQ tokenizer -> code/pretrained_models
#   bash scripts/download_weights.sh                 (XL, L, VQ: ~4.8 GB)
#   EXTRA="c2i_B_384.pt c2i_XXL_384.pt" bash scripts/download_weights.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p pretrained_models
hf download FoundationVision/LlamaGen vq_ds16_c2i.pt c2i_XL_384.pt c2i_L_384.pt ${EXTRA:-} --local-dir pretrained_models
# FID reference statistics (ImageNet 256, ADM suite), only needed for FID
if [[ "${FID_REF:-0}" == "1" ]]; then
  mkdir -p fid_ref
  curl -L -o fid_ref/VIRTUAL_imagenet256_labeled.npz \
    https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
fi
