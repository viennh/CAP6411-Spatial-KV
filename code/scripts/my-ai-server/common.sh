#!/usr/bin/env bash
# Shared helpers for the bv-ai-server launchers: the Exxact workstation (Ubuntu, no SLURM).
# Migrated from scripts/newton/*.slurm (2026-10-26), following PediatricCardiac's
# scripts/bv-ai-server/common.sh. Differences from Newton: no `module load`, no SLURM array
# (shards run as background processes, one per GPU), and GPU indices are whatever nvidia-smi
# lists on this machine.

set -euo pipefail

load_env_file() {
  ENV_FILE="${ENV_FILE:-${HOME}/.env}"
  if [[ -f "${ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
  fi
}

resolve_paths() {
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  # code/ of the repository this folder belongs to, unless SKV_CODE_ROOT says otherwise.
  SKV_CODE_ROOT="${SKV_CODE_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
  RESULTS_DIR="${RESULTS_DIR:-${SKV_CODE_ROOT}/results}"
  SAMPLES_DIR="${SAMPLES_DIR:-${SKV_CODE_ROOT}/samples}"
  LOG_DIR="${LOG_DIR:-${SKV_CODE_ROOT}/logs}"
  RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
  export SKV_CODE_ROOT RESULTS_DIR SAMPLES_DIR LOG_DIR RUN_ID
  mkdir -p "${RESULTS_DIR}" "${SAMPLES_DIR}" "${LOG_DIR}"
  cd "${SKV_CODE_ROOT}"
}

_source_conda() {
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    return 0
  fi
  local base
  for base in "${HOME}/miniforge3" "${HOME}/miniconda3" "${HOME}/anaconda3"; do
    if [[ -f "${base}/etc/profile.d/conda.sh" ]]; then
      # shellcheck disable=SC1091
      source "${base}/etc/profile.d/conda.sh"
      return 0
    fi
  done
  return 1
}

activate_python_env() {
  # $1: env name (default CONDA_ENV=spatialkv). The FID evaluator uses spatialkv-eval.
  local env="${1:-${CONDA_ENV:-spatialkv}}"
  if [[ "${USE_CONDA:-1}" == "0" ]]; then
    echo "USE_CONDA=0: using $(command -v python3)"
    return
  fi
  if ! _source_conda; then
    echo "ERROR: conda not found. Run scripts/my-ai-server/install_conda.sh first, or USE_CONDA=0." >&2
    exit 2
  fi
  if ! conda env list | awk '{print $1}' | grep -qx "${env}"; then
    conda create -n "${env}" python=3.11 -y
  fi
  conda activate "${env}"
}

# The torch build every result so far was measured with; require_gpu refuses any other.
SKV_TORCH="${SKV_TORCH:-2.9.1+cu128}"
SKV_TORCHVISION="${SKV_TORCHVISION:-0.24.1+cu128}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

install_deps() {
  # Same torch/torchvision as the M4 and Newton (envs/requirements.txt), so numbers stay comparable.
  # cu128 wheels cover Ampere through Blackwell (sm_120); TORCH_INDEX_URL overrides.
  INSTALL_DEPS="${INSTALL_DEPS:-1}"
  if [[ "${INSTALL_DEPS}" != "1" ]]; then
    return
  fi
  if [[ "$(uname -s)" == "Linux" ]]; then
    python3 -m pip install "torch==${SKV_TORCH%%+*}" "torchvision==${SKV_TORCHVISION%%+*}" \
      --index-url "${TORCH_INDEX_URL}" --quiet
  fi
  python3 -m pip install -r "${SKV_CODE_ROOT}/envs/requirements.txt" --quiet
  python3 - <<'PY'
import torch

print(f"  torch       : {torch.__version__}")
print(f"  torch cuda  : {torch.version.cuda}")
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    archs = getattr(torch.cuda, "get_arch_list", lambda: [])()
    print(f"  GPU compute : sm_{major}{minor}")
    if major >= 12 and not any("sm_120" in a for a in archs):
        raise SystemExit("Installed PyTorch has no sm_120 kernels for Blackwell; use the cu128 index.")
PY
}

install_t2i_deps() {
  # Text-to-image comparison (envs/requirements_t2i.txt), pinned to the installed torch so pip never swaps it.
  INSTALL_DEPS="${INSTALL_DEPS:-1}"
  if [[ "${INSTALL_DEPS}" != "1" ]]; then
    return
  fi
  local pins
  pins="$(mktemp)"
  python3 -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > "${pins}"
  python3 -m pip install -r "${SKV_CODE_ROOT}/envs/requirements_t2i.txt" -c "${pins}" --quiet
  rm -f "${pins}"
}

install_eval_deps() {
  # ADM evaluator (FID/IS/precision/recall) needs TensorFlow; it lives in its own env.
  INSTALL_DEPS="${INSTALL_DEPS:-1}"
  if [[ "${INSTALL_DEPS}" != "1" ]]; then
    return
  fi
  python3 -m pip install "tensorflow[and-cuda]" "numpy<2" scipy requests tqdm --quiet
}

require_torch() {
  # On 2026-10-29 an unpinned pip install replaced torch 2.9.1 with 2.15.0 but left torchvision behind:
  # latency.py crashed on `import torchvision`, and sampling (no torchvision) would have silently mixed
  # torch builds into the results. Refuse anything but SKV_TORCH / SKV_TORCHVISION.
  # ALLOW_TORCH_MISMATCH=1 runs anyway (numbers are then not comparable with earlier ones).
  if [[ "${ALLOW_TORCH_MISMATCH:-0}" == "1" ]]; then
    echo "  ALLOW_TORCH_MISMATCH=1: not checking the torch version"
    return 0
  fi
  local got
  # stdout only: torch prints allocator warnings (e.g. a deprecated PYTORCH_CUDA_ALLOC_CONF) on stderr
  got="$(python3 -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)" 2>/dev/null | tail -1 || true)"
  got="${got:-import failed (run: python3 -c 'import torch, torchvision')}"
  if [[ "${got}" != "${SKV_TORCH} ${SKV_TORCHVISION}" ]]; then
    echo "ERROR: expected torch ${SKV_TORCH} + torchvision ${SKV_TORCHVISION}, got: ${got}" >&2
    echo "  Restore with: python3 -m pip install torch==${SKV_TORCH%%+*} torchvision==${SKV_TORCHVISION%%+*} --index-url ${TORCH_INDEX_URL}" >&2
    exit 5
  fi
  echo "  torch OK    : ${got}"
}

require_gpu() {
  # Stop before any model loads if no GPU is usable: bench/common.py falls back to CPU silently
  # with --device auto, which would produce latency numbers from the wrong device.
  # ALLOW_CPU=1 runs anyway (a deliberate CPU smoke test).
  require_torch
  if [[ "${ALLOW_CPU:-0}" == "1" ]]; then
    echo "  ALLOW_CPU=1: not checking for a GPU"
    return 0
  fi
  if ! python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; torch.zeros(1, device='cuda'); print('  GPU OK:', torch.cuda.get_device_name(0))"; then
    echo "ERROR: no usable GPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>})." >&2
    echo "  Visible GPUs: $(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')" >&2
    echo "  Set CUDA_VISIBLE_DEVICES to one of them, or ALLOW_CPU=1 to run on CPU on purpose." >&2
    exit 3
  fi
}

require_idle_gpu() {
  # Latency numbers are only valid on a GPU nothing else is using. On 2026-10-27 two latency runs
  # and an FID sampling shard shared GPU 0, and XL batch-1 latency came out 1.5x the idle value.
  # Refuses if another compute process is on the GPU, and takes a per-GPU lock so two latency
  # runs can't overlap. ALLOW_BUSY=1 skips both (results are then contended).
  if [[ "${ALLOW_BUSY:-0}" == "1" ]]; then
    echo "  ALLOW_BUSY=1: not checking for other GPU jobs (results are contended)"
    return 0
  fi
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local idx="${CUDA_VISIBLE_DEVICES:-0}"
  idx="${idx%%,*}"
  exec 9> "${LOG_DIR}/.latency_gpu${idx}.lock"
  if ! flock -n 9; then
    echo "ERROR: another latency run holds GPU ${idx} (${LOG_DIR}/.latency_gpu${idx}.lock)." >&2
    exit 4
  fi
  local uuid others
  uuid="$(nvidia-smi -i "${idx}" --query-gpu=uuid --format=csv,noheader 2>/dev/null)" || return 0
  others="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader \
            2>/dev/null | grep -F "${uuid}" || true)"
  if [[ -n "${others}" ]]; then
    echo "ERROR: GPU ${idx} is busy; latency would be contended. Other compute processes:" >&2
    echo "${others}" | sed 's/^/    /' >&2
    echo "  Wait for them, pick an idle GPU (CUDA_VISIBLE_DEVICES), or ALLOW_BUSY=1 to run anyway." >&2
    exit 4
  fi
  echo "  GPU ${idx} idle: no other compute processes"
}

print_gpu_info() {
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  export PYTHONNOUSERSITE=1
  echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- nvidia-smi ---"
    nvidia-smi || true
    echo "------------------"
  else
    echo "nvidia-smi not found in PATH"
  fi
}

redirect_logs() {
  # $1: log name. Everything after this goes to logs/<name>_<RUN_ID>.{out,err}.
  local stem="${LOG_DIR}/$1_${RUN_ID}"
  # a reused RUN_ID (e.g. exported in the shell) must not interleave two runs in one file
  if [[ -e "${stem}.out" ]]; then
    stem="${stem}_$$"
  fi
  LOG_OUT="${stem}.out"
  LOG_ERR="${stem}.err"
  echo "All further output goes to log files:"
  echo "  stdout: ${LOG_OUT}"
  echo "  stderr: ${LOG_ERR}"
  exec > "${LOG_OUT}" 2> "${LOG_ERR}"
}

print_header() {
  echo "=== $1 (bv-ai-server) ==="
  echo "  Run ID    : ${RUN_ID}"
  echo "  Node      : $(hostname)"
  echo "  Code      : ${SKV_CODE_ROOT}"
  echo "  Git commit: $(git -C "${SKV_CODE_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "  Date      : $(date)"
}

require_file() {
  local path="$1"
  local label="${2:-file}"
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: ${label} not found: ${path}" >&2
    return 1
  fi
}
