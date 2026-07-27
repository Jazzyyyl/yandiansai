#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
CANDIDATE_NCNN_ROOT="${CANDIDATE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_1x1_direct_candidate}"

if [[ ! -d "$CANDIDATE_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated 1x1 direct candidate ncnn source"
  mkdir -p "$CANDIDATE_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$CANDIDATE_NCNN_ROOT"
    tar -xf -
  )
fi

log_cmd "patch conditional fp16sa 1x1 direct candidate routing"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_1x1_direct_candidate.py" \
  --ncnn-root "$CANDIDATE_NCNN_ROOT"

echo "patched 1x1 direct candidate ncnn source: $CANDIDATE_NCNN_ROOT"

