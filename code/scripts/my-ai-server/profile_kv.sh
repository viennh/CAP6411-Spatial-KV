#!/usr/bin/env bash
# bv-ai-server: profile a window of decoding passes per method and batch (bench/profile_kv.py): wall vs GPU-kernel
# time per pass, kernel launches, host syncs by source line, and the cache code's share. One idle GPU, as latency.sh.
#   F34: is Spatial-KV overhead-bound at small batch?   F36: why is it faster than StreamingLLM at max batch?
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/profile_kv.sh > /dev/null 2>&1 &
#   CUDA_VISIBLE_DEVICES=0 METHODS=vanilla@spatial128fa1000,vanilla BS=1,64 bash scripts/my-ai-server/profile_kv.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
load_env_file
resolve_paths
activate_python_env
# Spatial-KV vs StreamingLLM vs the full cache, at batch 1 (F34), 64 and the 24 GB max batch of the 128-slot caches (F36)
METHODS="${METHODS:-zipar16@spatial128fa1000,zipar16@streaming128,zipar16@masked}"
BS="${BS:-1,64,416}"
SKIP="${SKIP:-200}"; ACTIVE="${ACTIVE:-20}"
redirect_logs "profile_kv"
install_deps
print_gpu_info
require_idle_gpu
require_gpu
print_header "Spatial-KV profile"
echo "  Methods : ${METHODS}"
echo "  Batch   : ${BS}   Window: passes ${SKIP}..$((SKIP + ACTIVE))"
echo "============================================="
python3 -W default bench/profile_kv.py --gpt-model GPT-XL --methods "${METHODS}" --batch-sizes "${BS}" \
  --skip "${SKIP}" --active "${ACTIVE}" --out "${RESULTS_DIR}/profile_bv-ai-server.jsonl"
echo "=== profile done: $(date) ==="
