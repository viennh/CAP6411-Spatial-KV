#!/usr/bin/env bash
#SBATCH --job-name=skv-latency
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# TODO(Newton): pin ONE GPU model for every headline number, e.g. --constraint=<gpu-feature>
#               or --gres=gpu:<type>:1 (check `sinfo -o "%P %G %f"`). Record it in the report.
#SBATCH --exclusive
#
# Usage:  sbatch scripts/newton/latency.slurm                       (paper Table 1 setting)
#         METHODS=vanilla,zipar16 BS=1,8,32,64 sbatch scripts/newton/latency.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs results
module load anaconda 2>/dev/null || module load miniconda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate spatialkv
nvidia-smi
MODELS=${MODELS:-GPT-XL GPT-L}
METHODS=${METHODS:-vanilla,zipar16,zipar14,zipar12,zipar8,sjd16}
BS=${BS:-1}
for M in $MODELS; do
  python bench/latency.py --gpt-model "$M" --methods "$METHODS" --batch-sizes "$BS" \
    --n-warmup 2 --n-runs 5 --tag "newton-bs${BS//,/-}" --save-samples results/samples_newton
done
python bench/summarize.py results/latency_*.jsonl
