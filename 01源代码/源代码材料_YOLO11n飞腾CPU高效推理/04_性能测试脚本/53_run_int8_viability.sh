#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

THREADS="${THREADS:-8}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-20}"
GATE="${GATE:-1.15}"
MIN_PASS="${MIN_PASS:-2}"
INT8_FLOAT="${INT8_FLOAT:-1}"
DIRECT_INT8="${DIRECT_INT8:-1}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_conv_int8_viability.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_conv_int8_viability.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_int8_viability.md}"
TIMEOUT_SEC="${TIMEOUT_SEC:-120}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --gate) GATE="$2"; shift 2 ;;
    --min-pass) MIN_PASS="$2"; shift 2 ;;
    --int8-float) INT8_FLOAT="$2"; shift 2 ;;
    --direct-int8) DIRECT_INT8="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --timeout-sec) TIMEOUT_SEC="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner with INT8 viability target"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

mkdir -p "$(dirname "$OUT_JSON")"
"$PYTHON_BIN" "$ROOT/src/analysis/run_int8_viability_matrix.py" \
  --exe "$ROOT/build/ncnn_runner/ncnn_conv_int8_viability" \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --int8-float "$INT8_FLOAT" \
  --direct-int8 "$DIRECT_INT8" \
  --gate "$GATE" \
  --json "$OUT_JSON" \
  --timeout-sec "$TIMEOUT_SEC"

"$PYTHON_BIN" "$ROOT/src/analysis/int8_viability_report.py" \
  --input-json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD" \
  --gate "$GATE" \
  --min-pass "$MIN_PASS"

echo "INT8 viability report: $OUT_MD"

