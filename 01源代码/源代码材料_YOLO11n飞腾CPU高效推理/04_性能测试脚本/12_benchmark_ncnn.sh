#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PARAM=""
BIN=""
THREADS=8
LOOPS=20
POWER_SAVE=0
COOLING_DOWN=0
LOG="$ROOT/results/logs/ncnn_benchmark.log"
SHAPE="[640,640,3]"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --loops) LOOPS="$2"; shift 2 ;;
    --power-save) POWER_SAVE="$2"; shift 2 ;;
    --cooling-down) COOLING_DOWN="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$PARAM" ] || [ -z "$BIN" ]; then
  echo "Usage: bash scripts/12_benchmark_ncnn.sh --param MODEL.param --bin MODEL.bin [--threads 8 --loops 20]" >&2
  exit 2
fi

BENCHNCNN=""
if [ -n "${NCNN_BIN_DIR:-}" ]; then
  old_ifs="$IFS"
  IFS=':'
  for dir in $NCNN_BIN_DIR; do
    if [ -x "$dir/benchncnn" ]; then
      BENCHNCNN="$dir/benchncnn"
      break
    fi
  done
  IFS="$old_ifs"
fi
if [ -z "$BENCHNCNN" ]; then
  BENCHNCNN="$(command -v benchncnn 2>/dev/null || true)"
fi

if [ -z "$BENCHNCNN" ]; then
  echo "benchncnn not found. Set NCNN_BIN_DIR or add ncnn tools to PATH." >&2
  exit 127
fi

mkdir -p "$(dirname "$LOG")"
"$BENCHNCNN" "$LOOPS" "$THREADS" "$POWER_SAVE" -1 "$COOLING_DOWN" "param=$PARAM" "shape=$SHAPE" 2>&1 | tee "$LOG"
echo "wrote log: $LOG"

