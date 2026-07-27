#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_exact_profiled}"
PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_sgemm_phase_profiled}"

if [[ ! -d "$PROFILED_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated sgemm phase profiled ncnn source"
  mkdir -p "$PROFILED_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$PROFILED_NCNN_ROOT"
    tar -xf -
  )
fi

if [[ ! -f "$PROFILED_NCNN_ROOT/src/phyt_profile.cpp" ]]; then
  log_cmd "apply exact source timers to sgemm phase tree"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/179_patch_ncnn_conv_exact_timers.sh"
fi

log_cmd "patch fp16sa sgemm im2col/gemm phase timers"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_sgemm_phase_timers.py" \
  --ncnn-root "$PROFILED_NCNN_ROOT"

echo "patched sgemm phase timers: $PROFILED_NCNN_ROOT"

