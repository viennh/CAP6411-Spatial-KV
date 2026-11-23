#!/usr/bin/env bash
# bv-ai-server: COCO-2017 text-to-image comparison, end to end per method: sample (one shard per GPU in GPUS),
# then FID (clean-fid vs the 5k COCO reference images) + CLIP score. Methods: any AR method for LlamaGen T2I-XL
# (vanilla, zipar16@masked, sjd16, vanilla@spatial376fa1000, ...) or flux<steps>. Resumable; a method whose
# result exists is skipped unless RESCORE=1. Needs scripts/my-ai-server/download_t2i.sh once.
#
# KV budgets count the 120 caption tokens: spatial376 keeps 120 + 256 image tokens (25% of 1024).
#
# Usage:
#   GPUS="0 1" METHODS="vanilla zipar16@masked flux4" INSTALL_DEPS=0 nohup bash scripts/my-ai-server/coco_pipeline.sh > /dev/null 2>&1 &
#   # a method may carry a sampling seed, '<method>+s<seed>': a second vanilla set for FID-5k noise
#   GPUS="0 1" METHODS="vanilla+s1" INSTALL_DEPS=0 nohup bash scripts/my-ai-server/coco_pipeline.sh > /dev/null 2>&1 &
# Results: results/coco_<METHOD>_n<N>[_s<SEED>].json; samples: samples/coco_<METHOD>_n<N>[_s<SEED>]/;
# log: logs/coco_pipeline_<RUN_ID>.log
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
load_env_file
resolve_paths
activate_python_env
GPUS="${GPUS:-0}"; GPUS="${GPUS//,/ }"
read -r -a GPU_LIST <<< "${GPUS}"
N="${N:-5000}"
EVAL_GPU="${EVAL_GPU:-${GPU_LIST[0]}}"
LOG="${LOG_DIR}/coco_pipeline_${RUN_ID}.log"
echo "coco_pipeline log: ${LOG}"
exec >> "${LOG}" 2>&1
install_deps
install_t2i_deps
print_gpu_info
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" require_gpu     # torch pin + a usable GPU, before hours of sampling
for f in "${SKV_CODE_ROOT}/data/coco/captions_val2017_n${N}.json" "${SKV_CODE_ROOT}/data/coco/ref_val2017_n${N}_256"; do
  [[ -e "${f}" ]] || { echo "ERROR: ${f} missing; run scripts/my-ai-server/download_t2i.sh (it runs coco_prep.py)"; exit 2; }
done

failed=()
for ENTRY in ${METHODS:?set METHODS=\"vanilla zipar16@masked flux4 ...\"}; do
  METHOD="${ENTRY%%+s*}"
  SEED=0; [[ "${ENTRY}" == *+s* ]] && SEED="${ENTRY##*+s}"
  SUFFIX=""; [[ "${SEED}" != 0 ]] && SUFFIX="_s${SEED}"
  LABEL="${METHOD}${SUFFIX}"
  OUT_DIR="${SAMPLES_DIR}/coco_${METHOD}_n${N}${SUFFIX}"
  RES="${RESULTS_DIR}/coco_${METHOD}_n${N}${SUFFIX}.json"
  if [[ -s "${RES}" && "${RESCORE:-0}" != "1" ]]; then
    echo "[$(date)] ${LABEL}: already scored, skipping (RESCORE=1 to redo)"; continue
  fi
  B="${BATCH:-$([[ "${METHOD}" == flux* ]] && echo 8 || echo 16)}"    # per method, unless BATCH is set
  echo "[$(date)] ${LABEL}: sampling ${N} on GPUs ${GPUS} (batch ${B})"
  pids=()
  for k in "${!GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPU_LIST[$k]}" python3 -W ignore bench/sample_coco.py --method "${METHOD}" \
      --num-samples "${N}" --batch-size "${B}" --seed "${SEED}" --shard-id "${k}" --num-shards "${#GPU_LIST[@]}" \
      --out-dir "${OUT_DIR}" > "${LOG_DIR}/sample_coco_${METHOD}${SUFFIX}_${RUN_ID}_shard${k}.log" 2>&1 &
    pids+=("$!")
  done
  ok=1
  for pid in "${pids[@]}"; do wait "${pid}" || ok=0; done
  if [[ "${ok}" != 1 ]]; then
    echo "[$(date)] ${LABEL}: sampling FAILED, see logs/sample_coco_${LABEL}_${RUN_ID}_shard*.log"
    failed+=("${LABEL}"); continue
  fi
  echo "[$(date)] ${LABEL}: scoring on GPU ${EVAL_GPU}"
  if ! CUDA_VISIBLE_DEVICES="${EVAL_GPU}" python3 -W ignore bench/coco_eval.py --samples "${OUT_DIR}" \
      --num-samples "${N}" --out "${RES}" > "${LOG_DIR}/coco_eval_${LABEL}_${RUN_ID}.log" 2>&1; then
    echo "[$(date)] ${LABEL}: scoring FAILED, see logs/coco_eval_${LABEL}_${RUN_ID}.log"
    failed+=("${LABEL}"); continue
  fi
  echo "[$(date)] ${LABEL}: $(python3 -c "import json; r=json.load(open('${RES}')); print(f\"FID {r['fid_clean']:.2f}  CLIP {r['clip_score']:.2f}\")")"
done
if (( ${#failed[@]} )); then echo "[$(date)] done with failures: ${failed[*]}"; exit 1; fi
echo "[$(date)] all done"
