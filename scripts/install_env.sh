#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ECF_ENV_NAME:-ecf}"
PYTHON_VERSION="${ECF_PYTHON_VERSION:-3.12}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required. Install Miniconda or Miniforge first." >&2
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
fi

CUDA_TAG="cpu"
if command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_MAX="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  if [[ -n "$CUDA_MAX" ]] && awk "BEGIN {exit !($CUDA_MAX >= 12.4)}"; then
    CUDA_TAG="cu124"
  elif [[ -n "$CUDA_MAX" ]] && awk "BEGIN {exit !($CUDA_MAX >= 11.8)}"; then
    CUDA_TAG="cu118"
  fi
fi

if [[ "$CUDA_TAG" == "cpu" ]]; then
  conda run -n "$ENV_NAME" python -m pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cpu
else
  conda run -n "$ENV_NAME" python -m pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
fi

conda run -n "$ENV_NAME" python -m pip install \
  -r "$ROOT/requirements/base.txt" \
  -r "$ROOT/requirements/slicing.txt" \
  -r "$ROOT/requirements/llada-v.txt" \
  -r "$ROOT/requirements/dream-vl.txt"
conda run -n "$ENV_NAME" python -m pip install -e "${ROOT}[dev]"

echo "Environment ready. Activate it with: conda activate $ENV_NAME"
