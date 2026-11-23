#!/usr/bin/env bash
# bv-ai-server: FID-10k end to end for one or more methods: sample_fid.sh, then fid_eval.sh,
# one method after another. Resumable: rerunning skips finished images; a set whose score
# already exists in results/ is skipped unless RESCORE=1.
#
# Usage:
#   GPUS="0 1" METHODS="sjd16" INSTALL_DEPS=0 nohup bash scripts/my-ai-server/fid_pipeline.sh > /dev/null 2>&1 &
#   GPUS="0 1" METHODS="sjd16 vanilla@streaming128 vanilla@h2o128" INSTALL_DEPS=0 \
#     nohup bash scripts/my-ai-server/fid_pipeline.sh > /dev/null 2>&1 &
#   # a method may carry a sampling seed, '<method>+s<seed>': a second vanilla set for FID noise
#   GPUS="0 1" METHODS="vanilla vanilla+s1" INSTALL_DEPS=0 nohup bash scripts/my-ai-server/fid_pipeline.sh > /dev/null 2>&1 &
# Progress: logs/fid_pipeline_<RUN_ID>.log, plus each step's own logs/sample_fid_* and logs/fid_eval_*.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
MODEL="${MODEL:-GPT-XL}"; N="${N:-10000}"; CFG="${CFG:-2.0}"
GPUS="${GPUS:-0}"
EVAL_GPU="${EVAL_GPU:-${GPUS%% *}}"
mkdir -p "${CODE_ROOT}/logs"
LOG="${CODE_ROOT}/logs/fid_pipeline_${RUN_ID}.log"
echo "fid_pipeline log: ${LOG}"
exec >> "${LOG}" 2>&1

failed=()
for ENTRY in ${METHODS:?set METHODS=\"sjd16 ...\"}; do
  METHOD="${ENTRY%%+s*}"
  SEED=0; [[ "${ENTRY}" == *+s* ]] && SEED="${ENTRY##*+s}"
  SET="${MODEL}_${METHOD}_cfg${CFG}_n${N}"; [[ "${SEED}" != 0 ]] && SET+="_s${SEED}"
  if [[ -s "${CODE_ROOT}/results/fid_${SET}.txt" && "${RESCORE:-0}" != "1" ]]; then
    echo "[$(date)] ${SET}: already scored, skipping (RESCORE=1 to redo)"
    continue
  fi
  # one pipeline per set: two runs of the same set write the same sample folder (Nov 22, GPU 0 + GPU 1)
  LOCK="${CODE_ROOT}/samples/.${SET}.lock"
  mkdir -p "${CODE_ROOT}/samples"
  if ! mkdir "${LOCK}" 2>/dev/null; then
    echo "[$(date)] ${SET}: another pipeline holds ${LOCK} (pid $(cat "${LOCK}/pid" 2>/dev/null || echo '?')), skipping;"\
         "remove it if that run is gone"
    failed+=("${ENTRY}")
    continue
  fi
  echo $$ > "${LOCK}/pid"
  trap 'rm -rf "${LOCK}"' EXIT
  echo "[$(date)] ${SET}: sampling on GPUs ${GPUS}"
  if ! RUN_ID="${RUN_ID}_${METHOD}_s${SEED}" GPUS="${GPUS}" MODEL="${MODEL}" METHOD="${METHOD}" N="${N}" CFG="${CFG}" SEED="${SEED}" \
      bash "${SCRIPT_DIR}/sample_fid.sh"; then
    echo "[$(date)] ${SET}: sampling FAILED, see logs/sample_fid_${METHOD}_${RUN_ID}_${METHOD}_s${SEED}*"
    failed+=("${ENTRY}"); rm -rf "${LOCK}"
    continue
  fi
  echo "[$(date)] ${SET}: scoring on GPU ${EVAL_GPU}"
  if ! RUN_ID="${RUN_ID}_${METHOD}_s${SEED}" SETS="${SET}" CUDA_VISIBLE_DEVICES="${EVAL_GPU}" \
      bash "${SCRIPT_DIR}/fid_eval.sh"; then
    echo "[$(date)] ${SET}: scoring FAILED, see logs/fid_eval_${RUN_ID}_${METHOD}_s${SEED}.err"
    failed+=("${ENTRY}"); rm -rf "${LOCK}"
    continue
  fi
  echo "[$(date)] ${SET}: $(tr '\n' ' ' < "${CODE_ROOT}/results/fid_${SET}.txt")"
  rm -rf "${LOCK}"
done

if (( ${#failed[@]} )); then
  echo "[$(date)] done with failures: ${failed[*]}"
  exit 1
fi
echo "[$(date)] all done"
