#!/usr/bin/env bash
#SBATCH --job-name=skv-fid-sample
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# Shards are resumable: resubmitting skips images that already exist.
#   METHOD=zipar16 sbatch scripts/newton/sample_fid.slurm
#   then: python bench/sample_fid.py --out-dir <dir> --num-samples 10000 --pack-npz
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
module load anaconda 2>/dev/null || module load miniconda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate spatialkv
MODEL=${MODEL:-GPT-XL}; METHOD=${METHOD:-vanilla}; N=${N:-10000}; CFG=${CFG:-2.0}
OUT=${OUT:-samples/${MODEL}_${METHOD}_cfg${CFG}_n${N}}
python bench/sample_fid.py --gpt-model "$MODEL" --method "$METHOD" --num-samples "$N" --cfg-scale "$CFG" \
  --batch-size ${BATCH:-32} --shard-id "$SLURM_ARRAY_TASK_ID" --num-shards "${SLURM_ARRAY_TASK_COUNT:-4}" --out-dir "$OUT"
