#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"

log_cmd "apply branch timers before exact metadata upgrade"
PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/174_patch_ncnn_conv_branch_timers.sh"

log_cmd "upgrade convolution branch timers with exact kernel/channel metadata"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_conv_exact_timers.py" \
  --ncnn-root "$PROFILED_NCNN_ROOT"

echo "patched exact convolution timers: $PROFILED_NCNN_ROOT"

