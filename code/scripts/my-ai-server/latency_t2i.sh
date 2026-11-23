#!/usr/bin/env bash
# bv-ai-server: text-to-image latency, LlamaGen T2I-XL (AR methods) vs FLUX.1 [schnell] (bench/latency_t2i.py).
# One idle GPU, as latency.sh. Text encoding is outside the timed region for both.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency_t2i.sh > /dev/null 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 METHODS=vanilla,flux4 BS=1,8,16 bash scripts/my-ai-server/latency_t2i.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
load_env_file
resolve_paths
activate_python_env
METHODS="${METHODS:-vanilla,zipar16,zipar16@masked,zipar8@masked,sjd16,vanilla@spatial376fa1000,zipar16@spatial376fa1000,flux4}"
BS="${BS:-1,8,16}"
N_WARMUP="${N_WARMUP:-1}"; N_RUNS="${N_RUNS:-3}"
TAG="${TAG:-bv-ai-server-t2i}"
OUT="${OUT:-${RESULTS_DIR}/latency_t2i_bv-ai-server.jsonl}"
redirect_logs "latency_t2i"
install_deps
install_t2i_deps
print_gpu_info
require_idle_gpu
require_gpu
print_header "Spatial-KV T2I latency"
echo "  Methods : ${METHODS}"
echo "  Batch   : ${BS}   Runs: ${N_WARMUP} warm-up + ${N_RUNS} timed   Tag: ${TAG}"
echo "  Output  : ${OUT}"
echo "============================================="
python3 -W ignore bench/latency_t2i.py --methods "${METHODS}" --batch-sizes "${BS}" --n-warmup "${N_WARMUP}" \
  --n-runs "${N_RUNS}" --tag "${TAG}" --out "${OUT}"
python3 bench/summarize.py "${OUT}" --csv "${RESULTS_DIR}/latency_t2i_summary_bv-ai-server.csv"
echo "=== latency_t2i done: $(date) ==="
