#!/usr/bin/env bash
# Apple Silicon (MPS) dev environment. Usage: bash envs/setup_m4.sh
set -euo pipefail
ENV=${ENV:-spatialkv}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11
# Call the env's python by path: pyenv shims can shadow `python` even after `conda activate`.
PY="$(conda info --base)/envs/$ENV/bin/python"
"$PY" -m pip install -r "$(dirname "$0")/requirements.txt"
"$PY" -c "import torch; print(torch.__version__, 'mps', torch.backends.mps.is_available())"
