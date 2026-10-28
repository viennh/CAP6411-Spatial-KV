#!/usr/bin/env bash
# bv-ai-server launcher: latency / throughput / memory benchmark (no SLURM).
# Migrated from scripts/newton/latency.slurm.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/my-ai-server/latency.sh                 # paper Table 1 setting
#   CUDA_VISIBLE_DEVICES=0 METHODS=vanilla,zipar16 BS=1,8,32,64 bash scripts/my-ai-server/latency.sh
#   CUDA_VISIBLE_DEVICES=0 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency.sh &
#   # largest batch per method under a 24 GB cap (BS may mix numbers and 'max'):
#   CUDA_VISIBLE_DEVICES=1 METHODS=vanilla,vanilla@streaming128 BS=1,max MEM_CAP_GB=24 bash scripts/my-ai-server/latency.sh
#   # KV-policy preset (cost of each cache at batch 1 / 64 and the max batch it allows): see latency_kv.sh
#
# Use ONE GPU model for every headline number and record it in the report. Newton's --exclusive
# has no equivalent here: check nvidia-smi that nothing else runs on that GPU, or the latencies
# are contended (see results/*_contended.jsonl).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

load_env_file
resolve_paths
activate_python_env

MODELS="${MODELS:-GPT-XL GPT-L}"
METHODS="${METHODS:-vanilla,zipar16,zipar14,zipar12,zipar8,sjd16}"
BS="${BS:-1}"
N_WARMUP="${N_WARMUP:-2}"
N_RUNS="${N_RUNS:-5}"
TAG="${TAG:-bv-ai-server-bs${BS//,/-}}"
OUT="${OUT:-${RESULTS_DIR}/latency_bv-ai-server.jsonl}"   # this machine's runs stay in their own file
MEM_CAP_GB="${MEM_CAP_GB:-}"          # cap GPU memory for this process; 'max' batches fill up to it
MAX_BATCH_LIMIT="${MAX_BATCH_LIMIT:-0}"
EXTRA=()
[[ -n "${MEM_CAP_GB}" ]] && EXTRA+=(--mem-cap-gb "${MEM_CAP_GB}")
[[ "${MAX_BATCH_LIMIT}" != 0 ]] && EXTRA+=(--max-batch-limit "${MAX_BATCH_LIMIT}")

redirect_logs "latency"
install_deps
print_gpu_info
require_idle_gpu
require_gpu

print_header "Spatial-KV latency"
echo "  Models    : ${MODELS}"
echo "  Methods   : ${METHODS}"
echo "  Batch     : ${BS}"
echo "  Runs      : ${N_WARMUP} warm-up + ${N_RUNS} timed"
echo "  Mem cap   : ${MEM_CAP_GB:-none (whole GPU)}"
echo "  Tag       : ${TAG}"
echo "  Output    : ${OUT}"
echo "============================================="

for M in ${MODELS}; do
  python3 bench/latency.py --gpt-model "${M}" --methods "${METHODS}" --batch-sizes "${BS}" \
    --n-warmup "${N_WARMUP}" --n-runs "${N_RUNS}" --tag "${TAG}" --out "${OUT}" ${EXTRA[@]+"${EXTRA[@]}"} \
    --save-samples "${RESULTS_DIR}/samples_bv-ai-server"
done
python3 bench/summarize.py "${OUT}" \
  --csv "${RESULTS_DIR}/latency_summary_bv-ai-server.csv"

echo "=== latency done: $(date) ==="
