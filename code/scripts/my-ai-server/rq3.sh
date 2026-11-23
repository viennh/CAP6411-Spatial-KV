#!/usr/bin/env bash
# bv-ai-server: RQ3 grid, parallel decoding x KV cache budget (ImageNet, LlamaGen-XL).
#   PHASE=fid      FID-10k for every grid method (fid_pipeline.sh; skips sets already scored)
#   PHASE=latency  batches 1-64 and the largest batch under MEM_CAP_GB, all in one run (latency.sh, one idle GPU)
#   PHASE=report   join both into the speed / quality table and Pareto plot (bench/pareto.py)
#
# Grid: ZipAR window in WINDOWS x cache in CACHES (masked = unwritten slots masked, no eviction), plus BASELINES.
#
# Usage:
#   GPUS="0" PHASE=fid INSTALL_DEPS=0 nohup bash scripts/my-ai-server/rq3.sh > /dev/null 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 PHASE=latency INSTALL_DEPS=0 nohup bash scripts/my-ai-server/rq3.sh > /dev/null 2>&1 &
#   PHASE=report bash scripts/my-ai-server/rq3.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WINDOWS="${WINDOWS:-16 12 8}"
CACHES="${CACHES:-masked spatial256fa1000 spatial128fa1000 streaming128}"
BASELINES="${BASELINES:-vanilla vanilla@spatial128fa1000 vanilla@streaming128}"
MEM_CAP_GB="${MEM_CAP_GB:-24}"
methods=(${BASELINES})
for w in ${WINDOWS}; do for c in ${CACHES}; do methods+=("zipar${w}@${c}"); done; done

case "${PHASE:?set PHASE=fid|latency|report}" in
  fid)
    METHODS="${methods[*]}" exec bash "${SCRIPT_DIR}/fid_pipeline.sh" ;;
  latency)
    MODELS="${MODELS:-GPT-XL}" METHODS="$(IFS=,; echo "${methods[*]}")" BS="${BS:-1,8,16,32,64,max}" MEM_CAP_GB="${MEM_CAP_GB}" \
      N_WARMUP="${N_WARMUP:-1}" N_RUNS="${N_RUNS:-3}" TAG="${TAG:-bv-ai-server-rq3-cap${MEM_CAP_GB}}" \
      exec bash "${SCRIPT_DIR}/latency.sh" ;;
  report)
    cd "${SCRIPT_DIR}/../.."
    exec python3 bench/pareto.py --fid-dir "${RESULTS_DIR:-results}" --latency results/latency_bv-ai-server.jsonl \
      --mem-cap "${MEM_CAP_GB}" --plot results/rq3_pareto_cap${MEM_CAP_GB}.png ;;
  *) echo "unknown PHASE=${PHASE}" >&2; exit 2 ;;
esac
