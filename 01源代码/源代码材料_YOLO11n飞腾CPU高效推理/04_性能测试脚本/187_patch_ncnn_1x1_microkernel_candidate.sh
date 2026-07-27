#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
MICRO_NCNN_ROOT="${MICRO_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_1x1_microkernel_candidate}"
INCLUDE_BELOW_GATE="${INCLUDE_BELOW_GATE:-0}"

if [[ ! -d "$MICRO_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated 1x1 microkernel candidate ncnn source"
  mkdir -p "$MICRO_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$MICRO_NCNN_ROOT"
    tar -xf -
  )
fi

log_cmd "patch fp16sa 1x1 shape-specific microkernel candidate"
PATCH_ARGS=(--ncnn-root "$MICRO_NCNN_ROOT")
if [[ "$INCLUDE_BELOW_GATE" == "1" ]]; then
  PATCH_ARGS+=(--include-below-gate)
fi
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_1x1_microkernel_candidate.py" \
  "${PATCH_ARGS[@]}"

echo "patched 1x1 microkernel candidate ncnn source: $MICRO_NCNN_ROOT"

