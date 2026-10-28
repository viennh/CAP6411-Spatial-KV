#!/usr/bin/env bash
# bv-ai-server preset: cost of each KV cache policy, on top of latency.sh.
#   - batch 1 and 64: time per pass of the budgeted caches vs the official one (slot bookkeeping; the
#     attention term and H2O also compute attention in fp32 and decide per layer)
#   - 'max': the largest batch whose generation fits MEM_CAP_GB, and its throughput. This is what a
#     smaller cache buys; the whole 96 GB card would need batches of several hundred, so cap it.
#
# Usage (one idle GPU; latency.sh refuses a busy one):
#   CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency_kv.sh > /dev/null 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 MODELS=GPT-XL BS=max MEM_CAP_GB=48 bash scripts/my-ai-server/latency_kv.sh
#
# 'full' = no eviction through the budgeted cache (masks unwritten slots); compare it with the
# official cache to separate bookkeeping cost from eviction.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

KV_POLICIES="${KV_POLICIES:-full streaming128 h2o128 spatial128fa16 spatial256fa16}"
DECODERS="${DECODERS:-vanilla zipar16}"
methods=()
for d in ${DECODERS}; do
  methods+=("${d}")
  for k in ${KV_POLICIES}; do methods+=("${d}@${k}"); done
done

export MODELS="${MODELS:-GPT-XL}"
export METHODS="${METHODS:-$(IFS=,; echo "${methods[*]}")}"
export BS="${BS:-1,64,max}"
export MEM_CAP_GB="${MEM_CAP_GB:-24}"
export N_WARMUP="${N_WARMUP:-1}"
export N_RUNS="${N_RUNS:-3}"
export TAG="${TAG:-bv-ai-server-kv-cap${MEM_CAP_GB}}"
exec bash "${SCRIPT_DIR}/latency.sh"
