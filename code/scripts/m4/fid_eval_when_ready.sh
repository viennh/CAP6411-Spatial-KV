#!/usr/bin/env bash
# Wait for each M4 sample set's .npz, then score it with the ADM evaluator (TF env).
#   SETS="GPT-XL_vanilla_cfg2.0_n10000 GPT-XL_zipar16_cfg2.0_n10000" nohup bash scripts/m4/fid_eval_when_ready.sh > logs/m4_fid_eval.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
EVPY=${EVPY:-/opt/anaconda3/envs/spatialkv-eval/bin/python}
mkdir -p results
for SET in ${SETS:-GPT-XL_vanilla_cfg2.0_n10000 GPT-XL_zipar16_cfg2.0_n10000}; do
  NPZ=samples/$SET.npz
  until [ -f "$NPZ" ] && ! pgrep -f "pack-npz" >/dev/null; do sleep 120; done
  echo "[$(date)] evaluating $NPZ"
  (cd fid_ref && $EVPY ../LlamaGen-ZipAR/evaluations/c2i/evaluator.py VIRTUAL_imagenet256_labeled.npz "../$NPZ" 2>/dev/null) \
    | grep -E "Inception Score|FID|sFID|Precision|Recall" | tee "results/fid_${SET}.txt"
  echo "[$(date)] done $SET"
done
