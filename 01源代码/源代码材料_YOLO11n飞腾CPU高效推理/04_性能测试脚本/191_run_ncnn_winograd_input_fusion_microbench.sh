#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
EXE="${EXE:-$BUILD_DIR/ncnn_winograd_input_fusion_microbench}"
THREADS="${THREADS:-8}"
WARMUP="${WARMUP:-5}"
RUNS="${RUNS:-30}"
GATE="${GATE:-1.03}"
ERR_GATE="${ERR_GATE:-0.0}"
RAW_JSON="${RAW_JSON:-results/json/ncnn_winograd_input_fusion_microbench_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_input_fusion_microbench.json}"
CSV="${CSV:-results/raw_csv/ncnn_winograd_input_fusion_microbench.csv}"
MD="${MD:-docs/report/ncnn_winograd_input_fusion_microbench.md}"

mkdir -p "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ ! -x "$EXE" ]]; then
  log_cmd "build ncnn runner with winograd input fusion microbench"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$EXE" ]]; then
  echo "missing executable: $EXE" >&2
  exit 3
fi

log_cmd "run NCNN Winograd63 input transform-pack fusion prototype microbench"
"$EXE" --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" > "$RAW_JSON"

log_cmd "summarize NCNN Winograd63 input transform-pack fusion prototype microbench"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_winograd_input_fusion_microbench_report.py" \
  --raw-json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate "$GATE" \
  --err-gate "$ERR_GATE"

echo "winograd input fusion raw json: $RAW_JSON"
echo "winograd input fusion report: $MD"

