#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${ECF_DATA_ROOT:-$ROOT/data}"
ENV_NAME="${ECF_ENV_NAME:-ecf}"
mkdir -p "$DATA_ROOT"

if [[ -n "${ECF_DATASET_REPO:-}" ]]; then
  conda run -n "$ENV_NAME" hf download "$ECF_DATASET_REPO" \
    --repo-type dataset --local-dir "$DATA_ROOT"
elif [[ -n "${ECF_AUTHORIZED_DATA_ROOT:-}" ]]; then
  conda run -n "$ENV_NAME" python "$ROOT/scripts/prepare_datasets.py" \
    --source-root "$ECF_AUTHORIZED_DATA_ROOT" --output-root "$DATA_ROOT"
else
  cat >&2 <<'EOF'
Dataset setup needs one authorized source:
  ECF_DATASET_REPO=<released unified dataset repository>, or
  ECF_AUTHORIZED_DATA_ROOT=<directory containing licensed source datasets>.

This project does not bypass DocVQA/InfographicsVQA dataset licenses.
EOF
  exit 2
fi
