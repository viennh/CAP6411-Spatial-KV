#!/usr/bin/env bash
# bv-ai-server: Week 5 queue, one chain per GPU. Each step is an existing launcher with its own logs;
# a failed step is logged and the chain moves on.
#   GPU LAT_GPU (latency, must stay idle): latency_kv.sh (cost and max batch per cache policy),
#                                          then rq3.sh PHASE=latency (throughput of the RQ3 grid)
#   GPU FID_GPU (FID-10k):                 third seeds of Spatial-KV and StreamingLLM at 11%,
#                                          then rq3.sh PHASE=fid (the ZipAR window x cache grid)
# then rq3.sh PHASE=report once both chains are done.
#
# Usage (after require_torch passes; fix torch first if it does not):
#   INSTALL_DEPS=0 nohup bash scripts/my-ai-server/week5_queue.sh > /dev/null 2>&1 &
# Progress: logs/week5_queue_<RUN_ID>.log
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
set +e
resolve_paths
activate_python_env
require_torch || exit 5

LAT_GPU="${LAT_GPU:-1}"
FID_GPU="${FID_GPU:-0}"
SEED_METHODS="${SEED_METHODS:-vanilla@spatial64fa1000+s2 vanilla@streaming64+s2}"
export INSTALL_DEPS="${INSTALL_DEPS:-0}"
LOG="${LOG_DIR}/week5_queue_${RUN_ID}.log"
echo "week5_queue log: ${LOG}"
exec >> "${LOG}" 2>&1

step() {  # step <name> <command...>: run one launcher, log how it ended
  local name="$1"; shift
  echo "[$(date)] ${name}: start"
  local rc=0
  "$@" || rc=$?
  if [[ "${rc}" == 0 ]]; then echo "[$(date)] ${name}: done"; else echo "[$(date)] ${name}: FAILED (exit ${rc}), see its logs"; fi
}

(
  step "latency_kv (GPU ${LAT_GPU})" env CUDA_VISIBLE_DEVICES="${LAT_GPU}" RUN_ID="${RUN_ID}_kv" \
    bash "${SCRIPT_DIR}/latency_kv.sh"
  step "rq3 latency (GPU ${LAT_GPU})" env CUDA_VISIBLE_DEVICES="${LAT_GPU}" RUN_ID="${RUN_ID}_rq3lat" PHASE=latency \
    bash "${SCRIPT_DIR}/rq3.sh"
) &
lat=$!
(
  step "seeds: ${SEED_METHODS} (GPU ${FID_GPU})" env GPUS="${FID_GPU}" RUN_ID="${RUN_ID}_seeds" METHODS="${SEED_METHODS}" \
    bash "${SCRIPT_DIR}/fid_pipeline.sh"
  step "rq3 fid (GPU ${FID_GPU})" env GPUS="${FID_GPU}" RUN_ID="${RUN_ID}_rq3fid" PHASE=fid \
    bash "${SCRIPT_DIR}/rq3.sh"
) &
fid=$!
wait "${lat}" "${fid}"
step "rq3 report" env PHASE=report bash "${SCRIPT_DIR}/rq3.sh"
echo "[$(date)] all done"
