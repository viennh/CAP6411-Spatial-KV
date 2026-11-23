#!/usr/bin/env bash
# bv-ai-server launcher: KV-eviction fidelity (bench/kv_fidelity.py): KL / top-1 / dNLL of each budgeted
# cache against the no-eviction cache, replayed in each decoder's own order (bench/replay.py).
# Quality proxy only, not timing, so a busy GPU is fine (it is just slower).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/my-ai-server/kv_fidelity.sh                       # defaults below
#   CUDA_VISIBLE_DEVICES=1 DECODERS="vanilla zipar16 zipar8" KV=streaming128,spatial128fa1 \
#     INSTALL_DEPS=0 nohup bash scripts/my-ai-server/kv_fidelity.sh > /dev/null 2>&1 &
#
# One run per decoder in DECODERS, one after the other. Results go to
# results/kv_fidelity_<MODEL>_<decoder>[SUFFIX]_bv.jsonl (+ .npz maps), kept apart from the M4 files:
# bf16 kernels differ across devices, so compare policies within one machine.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

load_env_file
resolve_paths
activate_python_env

MODEL="${MODEL:-GPT-XL}"
DECODERS="${DECODERS:-vanilla zipar16}"
KV="${KV:-streaming128,h2o128,spatial128f,spatial64fa1,spatial128fa1,spatial128fa2,spatial256fa1}"
N_IMAGES="${N_IMAGES:-32}"
BATCH="${BATCH:-8}"
CFG="${CFG:-2.0}"
SEED="${SEED:-0}"
SUFFIX="${SUFFIX:-}"         # e.g. _h2o: a separate results file per study

redirect_logs "kv_fidelity"
install_deps
print_gpu_info
require_gpu

print_header "Spatial-KV fidelity"
echo "  Model     : ${MODEL}"
echo "  Decoders  : ${DECODERS}"
echo "  KV        : ${KV}"
echo "  Images    : ${N_IMAGES} (batch ${BATCH}, cfg ${CFG}, seed ${SEED})"
echo "============================================="

failed=()
for DEC in ${DECODERS}; do
  OUT="${OUT_DIR:-${RESULTS_DIR}}/kv_fidelity_${MODEL}_${DEC}${SUFFIX}_bv.jsonl"
  echo "[$(date)] ${DEC} -> ${OUT}"
  if ! python3 -W ignore bench/kv_fidelity.py --gpt-model "${MODEL}" --decoder "${DEC}" --kv "${KV}" \
      --n-images "${N_IMAGES}" --batch-size "${BATCH}" --cfg-scale "${CFG}" --seed "${SEED}" --out "${OUT}"; then
    echo "[$(date)] ${DEC}: FAILED (see ${LOG_ERR})"
    failed+=("${DEC}")
  fi
done

if (( ${#failed[@]} )); then
  echo "=== kv_fidelity done with failures: ${failed[*]} ($(date)) ==="
  exit 1
fi
echo "=== kv_fidelity done: $(date) ==="
