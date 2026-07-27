#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
WINO_NCNN_ROOT="${WINO_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_blocked_candidate}"

if [[ ! -d "$WINO_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated winograd blocked candidate ncnn source"
  mkdir -p "$WINO_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$WINO_NCNN_ROOT"
    tar -xf -
  )
fi

log_cmd "patch fp16sa Winograd63 blocked input-pack candidate"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_blocked_input_pack.py" \
  --ncnn-root "$WINO_NCNN_ROOT" \
  --project-root "$ROOT"

echo "patched winograd blocked candidate ncnn source: $WINO_NCNN_ROOT"

