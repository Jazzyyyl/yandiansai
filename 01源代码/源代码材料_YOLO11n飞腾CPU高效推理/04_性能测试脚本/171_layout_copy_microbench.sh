#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RAW_JSON="${RAW_JSON:-results/json/layout_copy_microbench_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/layout_copy_microbench.json}"
CSV="${CSV:-results/raw_csv/layout_copy_microbench.csv}"
MD="${MD:-docs/report/layout_copy_microbench.md}"
RUNS="${RUNS:-200}"
WARMUP="${WARMUP:-20}"
BUILD="${BUILD:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --raw-json) RAW_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) CSV="$2"; shift 2 ;;
    --md) MD="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$ROOT/build/ncnn_runner/layout_copy_microbench" ]]; then
  log_cmd "build layout copy microbench"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$ROOT/build/ncnn_runner/layout_copy_microbench" ]]; then
  echo "layout_copy_microbench binary not found" >&2
  exit 3
fi

log_cmd "run layout copy microbench"
LAYOUT_COPY_WARMUP="$WARMUP" \
LAYOUT_COPY_RUNS="$RUNS" \
"$ROOT/build/ncnn_runner/layout_copy_microbench" > "$RAW_JSON"

log_cmd "write layout copy microbench report"
"$PYTHON_BIN" "$ROOT/src/analysis/layout_copy_microbench_report.py" \
  --json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "layout copy raw json: $RAW_JSON"
echo "layout copy json: $OUT_JSON"
echo "layout copy csv: $CSV"
echo "layout copy md: $MD"

