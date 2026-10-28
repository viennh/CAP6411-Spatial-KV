#!/usr/bin/env bash
# bv-ai-server launcher: score packed sample sets with the ADM evaluator (FID, sFID, IS,
# precision, recall). Migrated from scripts/newton/fid_eval.slurm.
#
# Usage:
#   SETS="GPT-XL_vanilla_cfg2.0_n10000 GPT-XL_zipar16_cfg2.0_n10000" bash scripts/my-ai-server/fid_eval.sh
#   NPZ=samples/GPT-XL_sjd16_cfg2.0_n10000.npz CUDA_VISIBLE_DEVICES=1 bash scripts/my-ai-server/fid_eval.sh
#
# Needs the reference batch: FID_REF=1 bash scripts/download_weights.sh
# Runs in its own conda env (EVAL_ENV, default spatialkv-eval), since it needs TensorFlow.
# Scores go to results/fid_<set>.txt.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

load_env_file
resolve_paths
activate_python_env "${EVAL_ENV:-spatialkv-eval}"

REF="${REF:-${SKV_CODE_ROOT}/fid_ref/VIRTUAL_imagenet256_labeled.npz}"
if [[ -n "${NPZ:-}" ]]; then
  NPZS=("${NPZ}")
else
  NPZS=()
  for SET in ${SETS:?set SETS=\"<name> ...\" or NPZ=<file>}; do
    NPZS+=("${SAMPLES_DIR}/${SET}.npz")
  done
fi

redirect_logs "fid_eval"
install_eval_deps
print_gpu_info
require_file "${REF}" "FID reference batch (FID_REF=1 bash scripts/download_weights.sh)"

print_header "Spatial-KV FID evaluation"
echo "  Reference : ${REF}"
echo "  Sets      : ${NPZS[*]}"
echo "============================================="

missing=0
for F in "${NPZS[@]}"; do
  NAME="$(basename "${F%.npz}")"
  if [[ ! -f "${F}" ]]; then
    echo "ERROR: sample set not found: ${F}" >&2
    DIR="${F%.npz}"
    BASE="$(basename "${DIR}")"
    LEGACY="$(dirname "${DIR}")/${BASE%%.*}.npz"   # old sample_fid.py packed "<..>_cfg2.0_n10000" as "<..>_cfg2.npz"
    if [[ -f "${LEGACY}" ]]; then
      echo "  found ${LEGACY}: packed by the old sample_fid.py (with_suffix bug). Sync bench/sample_fid.py" >&2
      echo "  and rerun sample_fid.sh (it only repacks), or: mv '${LEGACY}' '${F}'" >&2
    elif [[ -d "${DIR}" ]]; then
      echo "  ${DIR} has $(find "${DIR}" -name '*.png' | wc -l) PNGs: sampling unfinished or not packed;" >&2
      echo "  rerun sample_fid.sh with the same METHOD (it resumes, then packs)." >&2
    else
      echo "  no samples at all: run sample_fid.sh for this METHOD first." >&2
    fi
    missing=1
    continue
  fi
  echo "[$(date)] evaluating ${F}"
  python3 LlamaGen-ZipAR/evaluations/c2i/evaluator.py "${REF}" "${F}" \
    | grep -E "Inception Score|FID|sFID|Precision|Recall" | tee "${RESULTS_DIR}/fid_${NAME}.txt"
  echo "[$(date)] done ${NAME}"
done

echo "=== fid_eval done: $(date) ==="
[[ "${missing}" == "0" ]] || { echo "ERROR: some sample sets were missing; see above." >&2; exit 1; }
