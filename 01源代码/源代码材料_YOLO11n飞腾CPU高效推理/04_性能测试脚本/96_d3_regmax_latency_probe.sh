#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

REGMAX_LIST="${REGMAX_LIST:-8,4}"
IMGSZ_LIST="${IMGSZ_LIST:-640,576}"
ARCH_DIR="${ARCH_DIR:-models/arch/d3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-models/ncnn/d3_regmax}"
RUNNER="${RUNNER:-build/ncnn_runner/ncnn_infer_bench}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
RUNS="${RUNS:-5}"
BASELINE_JSON="${BASELINE_JSON:-results/json/d3_baseline_freeze.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_regmax_latency_probe.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_regmax_latency_probe.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_regmax_latency_probe.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --regmax-list) REGMAX_LIST="$2"; shift 2 ;;
    --imgsz-list) IMGSZ_LIST="$2"; shift 2 ;;
    --arch-dir) ARCH_DIR="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --baseline-json) BASELINE_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner for D3 regmax probe"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run D3 RegMax / DFL-light latency probe"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_regmax_latency_probe.py" \
  --regmax-list "$REGMAX_LIST" \
  --imgsz-list "$IMGSZ_LIST" \
  --arch-dir "$ARCH_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --runner "$RUNNER" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --baseline-json "$BASELINE_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 regmax latency json: $OUT_JSON"
echo "D3 regmax latency csv: $OUT_CSV"
echo "D3 regmax latency md: $OUT_MD"

