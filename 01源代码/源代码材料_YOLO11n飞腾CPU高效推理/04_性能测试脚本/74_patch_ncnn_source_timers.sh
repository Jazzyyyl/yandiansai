#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"

"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_source_timers.py" \
  --ncnn-root "$PROFILED_NCNN_ROOT"

echo "patched profiled ncnn source: $PROFILED_NCNN_ROOT"

