#!/usr/bin/env bash
# UCF Newton (CUDA) environment. Run once on a login node:  bash envs/setup_newton.sh
#   EVAL=1 bash envs/setup_newton.sh   also builds the TensorFlow env for the ADM FID evaluator.
set -euo pipefail
ENV=${ENV:-spatialkv}
CUDA_WHL=${CUDA_WHL:-cu126}   # cu126 wheels still cover V100 (sm_70); use cu128 for Blackwell
# TODO(Newton): confirm the module name with `module avail` (anaconda/miniconda naming varies).
module load anaconda 2>/dev/null || module load miniconda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11
conda activate "$ENV"
pip install torch==2.9.1 torchvision==0.24.1 --index-url "https://download.pytorch.org/whl/$CUDA_WHL"
pip install numpy pillow tqdm scipy
python -c "import torch; print(torch.__version__, torch.version.cuda)"

if [[ "${EVAL:-0}" == "1" ]]; then
  # ADM evaluator (FID/IS/precision/recall) needs TensorFlow; keep it out of the torch env.
  conda env list | grep -q "^$ENV-eval " || conda create -y -n "$ENV-eval" python=3.11
  conda activate "$ENV-eval"
  pip install "tensorflow[and-cuda]" "numpy<2" scipy requests tqdm
fi
