#!/usr/bin/env bash
# bv-ai-server launcher: FID sample generation, sharded across GPUs, then packed into one .npz.
# Migrated from scripts/newton/sample_fid.slurm: the SLURM array becomes one background process
# per GPU in GPUS (shard k runs on the k-th listed GPU).
#
# Usage:
#   GPUS="0" METHOD=zipar16 bash scripts/my-ai-server/sample_fid.sh
#   GPUS="0 1" METHOD=vanilla@streaming128 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/sample_fid.sh &
#
# Shards are resumable: rerunning skips images that already exist. The packed file is
# samples/<MODEL>_<METHOD>_cfg<CFG>_n<N>[_s<SEED>].npz, which fid_eval.sh scores. SEED (default 0)
# changes every batch's sampling seed; a non-zero seed gets its own set (FID noise estimate).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

load_env_file
resolve_paths
activate_python_env

GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
GPUS="${GPUS//,/ }"
MODEL="${MODEL:-GPT-XL}"
METHOD="${METHOD:-vanilla}"
N="${N:-10000}"
CFG="${CFG:-2.0}"
BATCH="${BATCH:-32}"
SEED="${SEED:-0}"
SEED_SUFFIX=""; [[ "${SEED}" != 0 ]] && SEED_SUFFIX="_s${SEED}"
OUT="${OUT:-${SAMPLES_DIR}/${MODEL}_${METHOD}_cfg${CFG}_n${N}${SEED_SUFFIX}}"
read -r -a GPU_LIST <<< "${GPUS}"
NUM_SHARDS="${#GPU_LIST[@]}"

redirect_logs "sample_fid_${METHOD}"
install_deps
print_gpu_info
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" require_gpu

print_header "Spatial-KV FID sampling"
echo "  Model     : ${MODEL}"
echo "  Method    : ${METHOD}"
echo "  Samples   : ${N} (cfg ${CFG}, batch ${BATCH}, seed ${SEED})"
echo "  GPUs      : ${GPUS} (${NUM_SHARDS} shards)"
echo "  Output    : ${OUT}"
echo "============================================="

pids=()
for k in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$k]}" python3 -W ignore bench/sample_fid.py \
    --gpt-model "${MODEL}" --method "${METHOD}" --num-samples "${N}" --cfg-scale "${CFG}" \
    --batch-size "${BATCH}" --seed "${SEED}" --shard-id "${k}" --num-shards "${NUM_SHARDS}" --out-dir "${OUT}" \
    > "${LOG_DIR}/sample_fid_${METHOD}_${RUN_ID}_shard${k}.log" 2>&1 &
  pids+=("$!")
  echo "  shard ${k} on GPU ${GPU_LIST[$k]}: pid $! (log sample_fid_${METHOD}_${RUN_ID}_shard${k}.log)"
done

failed=0
for k in "${!pids[@]}"; do
  if ! wait "${pids[$k]}"; then
    echo "ERROR: shard ${k} failed; see its log. Rerun to resume." >&2
    failed=1
  fi
done
[[ "${failed}" == "0" ]] || exit 1

python3 bench/sample_fid.py --out-dir "${OUT}" --num-samples "${N}" --pack-npz
echo "=== sample_fid done: $(date) ==="
