#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$ROOT/scripts/install_env.sh"
bash "$ROOT/scripts/download_models.sh"
bash "$ROOT/scripts/download_datasets.sh"

echo "ECF setup complete."
