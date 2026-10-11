#!/usr/bin/env bash
# Generate FID-10k sample sets on the M4, one method after another (resumable).
#   METHODS="vanilla zipar16" nohup bash scripts/m4/fid_samples.sh > logs/m4_fid.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/opt/anaconda3/envs/spatialkv/bin/python}
MODEL=${MODEL:-GPT-XL}; N=${N:-10000}; CFG=${CFG:-2.0}; BATCH=${BATCH:-16}
for METHOD in ${METHODS:-vanilla zipar16}; do
  OUT=samples/${MODEL}_${METHOD}_cfg${CFG}_n${N}
  echo "[$(date)] start $METHOD -> $OUT"
  $PY -W ignore bench/sample_fid.py --gpt-model "$MODEL" --method "$METHOD" --num-samples "$N" \
      --cfg-scale "$CFG" --batch-size "$BATCH" --out-dir "$OUT" \
    && $PY bench/sample_fid.py --out-dir "$OUT" --num-samples "$N" --pack-npz
  echo "[$(date)] done $METHOD (exit $?)"
done
