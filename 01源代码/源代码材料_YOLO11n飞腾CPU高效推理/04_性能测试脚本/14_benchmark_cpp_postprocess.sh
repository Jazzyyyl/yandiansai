#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/cpp_postprocess}"
BIN="$BUILD_DIR/nms_bench"
OUT="${OUT:-$ROOT/results/json/p8_cpp_nms_benchmark.json}"

if [ ! -x "$BIN" ]; then
  bash "$ROOT/scripts/13_build_cpp_postprocess.sh"
fi

mkdir -p "$(dirname "$OUT")"
"$BIN" "$@" | tee "$OUT"
echo "wrote: $OUT"

