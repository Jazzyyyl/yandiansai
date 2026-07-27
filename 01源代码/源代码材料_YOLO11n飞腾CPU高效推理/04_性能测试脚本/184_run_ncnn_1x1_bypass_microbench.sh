#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
EXE="${EXE:-$BUILD_DIR/ncnn_1x1_bypass_microbench}"
THREADS="${THREADS:-8}"
WARMUP="${WARMUP:-5}"
RUNS="${RUNS:-30}"
GATE="${GATE:-1.05}"
RAW_JSON="${RAW_JSON:-results/json/ncnn_1x1_bypass_microbench_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_1x1_bypass_microbench.json}"
CSV="${CSV:-results/raw_csv/ncnn_1x1_bypass_microbench.csv}"
MD="${MD:-docs/report/ncnn_1x1_bypass_microbench.md}"

mkdir -p "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ ! -x "$EXE" ]]; then
  log_cmd "build ncnn runner with 1x1 bypass microbench"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$EXE" ]]; then
  echo "missing executable: $EXE" >&2
  exit 3
fi

log_cmd "run NCNN 1x1 BT-bypass prototype microbench"
"$EXE" --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" > "$RAW_JSON"

log_cmd "summarize NCNN 1x1 BT-bypass prototype microbench"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_1x1_bypass_microbench_report.py" \
  --raw-json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate "$GATE"

echo "1x1 bypass raw json: $RAW_JSON"
echo "1x1 bypass report: $MD"

