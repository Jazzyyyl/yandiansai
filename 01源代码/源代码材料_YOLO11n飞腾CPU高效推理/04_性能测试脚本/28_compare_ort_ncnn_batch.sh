#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
DUMP_BIN="${DUMP_BIN:-$BUILD_DIR/ncnn_dump_output}"

if [ ! -x "$DUMP_BIN" ]; then
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

"$PYTHON_BIN" "$ROOT/src/validation/compare_ort_ncnn_batch.py" \
  --dump-bin "$DUMP_BIN" \
  "$@"

