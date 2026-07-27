#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_infer_bench}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-5}"
RUNS="${RUNS:-20}"
REPEATS="${REPEATS:-3}"
OUT_JSON="${OUT_JSON:-results/json/d3_decodeaware_phytium_latency.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_decodeaware_phytium_latency.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_decodeaware_phytium_latency.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$RUNNER" ]]; then
  log_cmd "build native NCNN runner"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

log_cmd "run D3 DecodeAware Phytium latency gate"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_decodeaware_phytium_latency.py" \
  --runner "$RUNNER" \
  --imgsz "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --repeats "$REPEATS" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 DecodeAware Phytium latency json: $OUT_JSON"
echo "D3 DecodeAware Phytium latency csv: $OUT_CSV"
echo "D3 DecodeAware Phytium latency md: $OUT_MD"

