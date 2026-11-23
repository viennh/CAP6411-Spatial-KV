#!/usr/bin/env bash
# bv-ai-server: H2O ablation (report §5.7). Why does H2O trail Spatial-KV / StreamingLLM at 11% (FID 6.39 vs 5.59 /
# 5.67)? Three differences from Spatial-KV's A_k, switched one at a time (kv_cache.py, H2OPolicy):
#   m      score = mean attention per query that could see the token, instead of the paper's accumulated sum
#   s<n>   keep n image tokens as attention sinks (paper H2O: none)
#   r<n>   recent-window size (default: half the budget, 63 at 128 / 31 at 64)
# Two jobs in parallel, on two GPUs:
#   1. KL / top-1 / dNLL against the no-eviction cache (kv_fidelity.sh), raster and ZipAR-16 order, 32 images
#      -> results/kv_fidelity_GPT-XL_<decoder>_h2o_bv.jsonl
#   2. FID-10k for the H2O variants at budget 64 (fid_pipeline.sh) -> results/fid_GPT-XL_<method>_cfg2.0_n10000.txt
# Neither is a timing run, so the GPUs need not be idle.
#
# Usage (after syncing code/):
#   INSTALL_DEPS=0 nohup bash scripts/my-ai-server/h2o_ablation.sh > /dev/null 2>&1 &
#   KL_GPU=0 FID_GPUS="1" FID_METHODS="vanilla@h2o64m" INSTALL_DEPS=0 nohup bash scripts/my-ai-server/h2o_ablation.sh > /dev/null 2>&1 &
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${CODE_ROOT}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
KL_GPU="${KL_GPU:-0}"
FID_GPUS="${FID_GPUS:-1}"
KV="${KV:-streaming128,spatial128fa1000,h2o128,h2o128m,h2o128s4,h2o128s4m,h2o128s4r16m,h2o128s4r32m,h2o128s4r96m,h2o128r16,streaming64,spatial64fa1000,h2o64,h2o64m,h2o64s4,h2o64s4m,h2o64s4r16m}"
FID_METHODS="${FID_METHODS:-vanilla@h2o64m vanilla@h2o64s4m}"
mkdir -p logs
LOG="logs/h2o_ablation_${RUN_ID}.log"
exec >> "${LOG}" 2>&1
echo "[$(date)] H2O ablation ${RUN_ID}: KL on GPU ${KL_GPU}, FID (${FID_METHODS}) on GPUs ${FID_GPUS}"

CUDA_VISIBLE_DEVICES="${KL_GPU}" RUN_ID="${RUN_ID}_kl" DECODERS="vanilla zipar16" KV="${KV}" SUFFIX="_h2o" \
  N_IMAGES="${N_IMAGES:-32}" bash "${SCRIPT_DIR}/kv_fidelity.sh" &
KL_PID=$!
fid_rc=0
if [[ -n "${FID_METHODS}" ]]; then
  RUN_ID="${RUN_ID}_fid" GPUS="${FID_GPUS}" METHODS="${FID_METHODS}" bash "${SCRIPT_DIR}/fid_pipeline.sh" || fid_rc=$?
fi
wait "${KL_PID}"; kl_rc=$?
echo "[$(date)] KL exit ${kl_rc} (logs/kv_fidelity_${RUN_ID}_kl.*), FID exit ${fid_rc} (logs/fid_pipeline_${RUN_ID}_fid.log)"
grep -h '"kv"' results/kv_fidelity_GPT-XL_*_h2o_bv.jsonl >/dev/null 2>&1 && echo "KL results: results/kv_fidelity_GPT-XL_{vanilla,zipar16}_h2o_bv.jsonl"
for m in ${FID_METHODS}; do
  f="results/fid_GPT-XL_${m}_cfg2.0_n10000.txt"; [[ -s "$f" ]] && echo "  ${m}: $(tr '\n' ' ' < "$f")"
done
(( kl_rc == 0 && fid_rc == 0 )) && echo "[$(date)] all done" || { echo "[$(date)] done with failures"; exit 1; }
