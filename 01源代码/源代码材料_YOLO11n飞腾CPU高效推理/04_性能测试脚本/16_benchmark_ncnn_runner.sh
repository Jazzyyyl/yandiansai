#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
BIN="$BUILD_DIR/ncnn_infer_bench"
OUT="${OUT:-$ROOT/results/json/p7_ncnn_infer_benchmark.json}"

if [ ! -x "$BIN" ]; then
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

mkdir -p "$(dirname "$OUT")"
"$BIN" "$@" | tee "$OUT"
echo "wrote: $OUT"

