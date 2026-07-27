#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"

if [[ ! -d "$PROFILED_NCNN_ROOT" ]]; then
  log_cmd "prepare profiled ncnn source"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/73_prepare_ncnn_profiled_source.sh"
fi

log_cmd "apply base source timers"
PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/74_patch_ncnn_source_timers.sh"

log_cmd "apply convolution branch timers"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_conv_branch_timers.py" \
  --ncnn-root "$PROFILED_NCNN_ROOT"

echo "patched convolution branch timers: $PROFILED_NCNN_ROOT"

