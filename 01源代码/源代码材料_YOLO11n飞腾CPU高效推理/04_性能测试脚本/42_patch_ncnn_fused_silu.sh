#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
NCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}"

"$PYTHON_BIN" "$ROOT/src/ncnn/patch_ncnn_fused_silu.py" --ncnn-root "$NCNN_ROOT"

log_cmd "rebuild patched NCNN static library"
if ! cmake --build "$NCNN_BUILD_DIR" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"; then
  cmake --build "$NCNN_BUILD_DIR" --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
fi

log_cmd "rebuild local NCNN runners against patched library"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

echo "patched fused SiLU NCNN root: $NCNN_ROOT"

