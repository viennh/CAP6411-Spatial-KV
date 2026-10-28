#!/usr/bin/env bash
# Make sure conda exists on bv-ai-server and create the spatialkv env (no sudo).
# Uses an existing conda (e.g. ~/miniconda3) if there is one; otherwise installs Miniforge.
#
# Usage:
#   bash scripts/my-ai-server/install_conda.sh
#   CONDA_PREFIX_DIR=$PWD/.miniforge3 bash scripts/my-ai-server/install_conda.sh

set -euo pipefail

CONDA_PREFIX_DIR="${CONDA_PREFIX_DIR:-${HOME}/miniforge3}"
MINIFORGE_VERSION="${MINIFORGE_VERSION:-25.3.1-0}"
INSTALLER="Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh"
URL="https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/${INSTALLER}"
TMP_DIR="${TMPDIR:-/tmp}"
INSTALLER_PATH="${TMP_DIR}/${INSTALLER}"
ENV_NAME="${ENV_NAME:-spatialkv}"

if command -v conda >/dev/null 2>&1; then
  echo "conda already available: $(command -v conda)"
  eval "$(conda shell.bash hook)"
elif [[ -x "${CONDA_PREFIX_DIR}/bin/conda" ]]; then
  echo "conda already installed at ${CONDA_PREFIX_DIR}"
  # shellcheck disable=SC1091
  source "${CONDA_PREFIX_DIR}/etc/profile.d/conda.sh"
else
  mkdir -p "$(dirname "${CONDA_PREFIX_DIR}")" "${TMP_DIR}"
  echo "Downloading ${URL}"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -o "${INSTALLER_PATH}" "${URL}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${INSTALLER_PATH}" "${URL}"
  else
    echo "ERROR: need curl or wget to download Miniforge." >&2
    exit 2
  fi
  echo "Installing Miniforge to ${CONDA_PREFIX_DIR}"
  bash "${INSTALLER_PATH}" -b -p "${CONDA_PREFIX_DIR}"
  # Initialize only this shell; don't touch ~/.bashrc on a shared server.
  # shellcheck disable=SC1091
  source "${CONDA_PREFIX_DIR}/etc/profile.d/conda.sh"
  conda config --set auto_activate_base false
  conda config --add channels conda-forge >/dev/null 2>&1 || true
  conda config --set channel_priority flexible
fi
conda --version

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "env ${ENV_NAME} already exists"
else
  conda create -n "${ENV_NAME}" python=3.11 -y
fi

echo ""
echo "Ready. For future sessions, run:"
echo "  eval \"\$(conda shell.bash hook)\" && conda activate ${ENV_NAME}"
echo "The launchers activate it themselves; the first run installs torch (INSTALL_DEPS=1)."
