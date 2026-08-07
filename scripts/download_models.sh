#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_ROOT="${ECF_MODELS_ROOT:-$ROOT/models}"
THIRD_PARTY="${ECF_THIRD_PARTY_ROOT:-$ROOT/third_party}"
ENV_NAME="${ECF_ENV_NAME:-ecf}"
mkdir -p "$MODELS_ROOT" "$THIRD_PARTY"

clone_at() {
  local url="$1" destination="$2" revision="$3"
  if [[ ! -d "$destination/.git" ]]; then
    git clone "$url" "$destination"
  fi
  git -C "$destination" fetch --tags origin
  git -C "$destination" checkout --detach "$revision"
}

clone_at https://github.com/inclusionAI/LLaDA2.0-Uni.git \
  "$THIRD_PARTY/LLaDA2.0-Uni" 80bd246ae8d358f5232255c05fc608175cd54ee4
clone_at https://github.com/ML-GSAI/LLaDA-V.git \
  "$THIRD_PARTY/LLaDA-V" f8b02ce04b09f4f271fe55a3652059a73bbc7a32

download() {
  local repo="$1"
  conda run -n "$ENV_NAME" hf download "$repo" --local-dir "$MODELS_ROOT/$repo"
}

download inclusionAI/LLaDA2.0-Uni
download GSAI-ML/LLaDA-V
download Dream-org/Dream-VL-7B
download openbmb/VisRAG-Ret
