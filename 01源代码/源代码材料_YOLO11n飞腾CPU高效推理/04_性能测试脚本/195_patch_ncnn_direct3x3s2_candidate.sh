#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
DIRECT_NCNN_ROOT="${DIRECT_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_direct3x3s2_candidate}"
PATCH_MODE="${PATCH_MODE:-both}"

if [[ ! -d "$DIRECT_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated direct3x3s2 candidate ncnn source"
  mkdir -p "$DIRECT_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$DIRECT_NCNN_ROOT"
    tar -xf -
  )
fi

log_cmd "patch fp16sa direct 3x3 stride-2 exact-shape candidate"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_direct3x3s2_candidate.py" \
  --ncnn-root "$DIRECT_NCNN_ROOT" \
  --mode "$PATCH_MODE"

echo "patched direct3x3s2 candidate ncnn source: $DIRECT_NCNN_ROOT mode=$PATCH_MODE"

