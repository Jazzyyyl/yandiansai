#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
VIDEO="${VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
FRAMES="${FRAMES:-20}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
EXE="${EXE:-$BUILD_DIR/first_layer_blob2_fusion_probe}"
RAW_JSON="${RAW_JSON:-results/json/first_layer_blob2_fusion_probe_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/first_layer_blob2_fusion_probe.json}"
CSV="${CSV:-results/raw_csv/first_layer_blob2_fusion_probe.csv}"
MD="${MD:-docs/report/first_layer_blob2_fusion_probe.md}"
BUDGET_JSON="${BUDGET_JSON:-results/json/first_layer_fusion_budget.json}"

mkdir -p "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ ! -x "$EXE" ]]; then
  log_cmd "first_layer_blob2_fusion_probe missing; building NCNN runner"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -f "$BUDGET_JSON" ]]; then
  PYTHON_BIN="$PYTHON_BIN" bash "$ROOT/scripts/200_first_layer_fusion_budget.sh"
fi

log_cmd "run blob2 fused-boundary probe frames=$FRAMES threads=$THREADS"
"$EXE" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$VIDEO" \
  --input-size "$IMGSZ" \
  --frames "$FRAMES" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --threads "$THREADS" \
  > "$RAW_JSON"

"$PYTHON_BIN" "$ROOT/src/analysis/first_layer_blob2_fusion_probe_report.py" \
  --raw-json "$RAW_JSON" \
  --budget-json "$BUDGET_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "first-layer blob2 fusion probe report: $MD"

