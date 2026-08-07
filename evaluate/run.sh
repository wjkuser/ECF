#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <ecf|fixed_topk> <dataset>" >&2
  exit 2
fi

METHOD="$1"
DATASET="$2"
shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-llada2uni}"
K="${K:-3}"
DEVICE="${DEVICE:-cuda:0}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/$METHOD/$MODEL/$DATASET}"
mkdir -p "$OUTPUT_DIR"

ecf-eval \
  --method "$METHOD" \
  --model "$MODEL" \
  --dataset "$DATASET" \
  --k "$K" \
  --device "$DEVICE" \
  --output-dir "$OUTPUT_DIR" \
  --resume \
  "$@" 2>&1 | tee -a "$OUTPUT_DIR/run.log"
