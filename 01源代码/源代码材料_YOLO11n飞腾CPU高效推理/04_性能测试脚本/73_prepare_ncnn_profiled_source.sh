#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"
FORCE_PROFILED="${FORCE_PROFILED:-0}"

if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
  echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
  exit 2
fi

case "$PROFILED_NCNN_ROOT" in
  /home/thtf/opt/ncnn_*_profiled|/home/thtf/opt/ncnn_20240410_profiled) ;;
  *)
    echo "refuse to prepare unexpected profiled root: $PROFILED_NCNN_ROOT" >&2
    exit 2
    ;;
esac

if [[ -d "$PROFILED_NCNN_ROOT" && "$FORCE_PROFILED" == "1" ]]; then
  rm -rf "$PROFILED_NCNN_ROOT"
fi

if [[ ! -d "$PROFILED_NCNN_ROOT" ]]; then
  log_cmd "copy ncnn source to private profiled tree"
  cp -a "$BASE_NCNN_ROOT" "$PROFILED_NCNN_ROOT"
fi

echo "profiled ncnn source: $PROFILED_NCNN_ROOT"

