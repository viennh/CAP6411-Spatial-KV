#!/usr/bin/env bash
#SBATCH --job-name=skv-fid-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# NPZ=samples/GPT-XL_vanilla_cfg2.0_n10000.npz sbatch scripts/newton/fid_eval.slurm
# Needs: EVAL=1 bash envs/setup_newton.sh  and  FID_REF=1 bash scripts/download_weights.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs results
module load anaconda 2>/dev/null || module load miniconda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate spatialkv-eval
python LlamaGen-ZipAR/evaluations/c2i/evaluator.py fid_ref/VIRTUAL_imagenet256_labeled.npz "$NPZ" \
  | tee "results/fid_$(basename "${NPZ%.npz}").txt"
