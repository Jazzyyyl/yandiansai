#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
EXE="${EXE:-$BUILD_DIR/ncnn_direct3x3s2_microbench}"
THREADS="${THREADS:-8}"
WARMUP="${WARMUP:-5}"
RUNS="${RUNS:-20}"
GATE="${GATE:-1.08}"
MAX_ABS_GATE="${MAX_ABS_GATE:-0.08}"
MEAN_ABS_GATE="${MEAN_ABS_GATE:-0.01}"
RAW_JSON="${RAW_JSON:-results/json/ncnn_direct3x3s2_microbench_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_direct3x3s2_microbench.json}"
CSV="${CSV:-results/raw_csv/ncnn_direct3x3s2_microbench.csv}"
MD="${MD:-docs/report/ncnn_direct3x3s2_microbench.md}"

mkdir -p "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ ! -x "$EXE" ]]; then
  log_cmd "build ncnn runner with direct 3x3s2 microbench"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$EXE" ]]; then
  echo "missing executable: $EXE" >&2
  exit 3
fi

log_cmd "run NCNN direct 3x3 stride-2 microbench"
"$EXE" --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" > "$RAW_JSON"

log_cmd "summarize NCNN direct 3x3 stride-2 microbench"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_direct3x3s2_microbench_report.py" \
  --raw-json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate "$GATE" \
  --max-abs-gate "$MAX_ABS_GATE" \
  --mean-abs-gate "$MEAN_ABS_GATE"

echo "direct3x3s2 raw json: $RAW_JSON"
echo "direct3x3s2 report: $MD"

