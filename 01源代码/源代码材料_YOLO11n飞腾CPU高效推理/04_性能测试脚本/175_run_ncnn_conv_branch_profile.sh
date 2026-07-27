#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"
RUNNER="${RUNNER:-build/ncnn_runner_profiled/ncnn_infer_bench}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-0}"
RUNS="${RUNS:-3}"
BUILD="${BUILD:-1}"
RAW_JSON="${RAW_JSON:-results/json/ncnn_conv_branch_profile_yolo11n_640_raw.json}"
SUMMARY_JSON="${SUMMARY_JSON:-results/json/ncnn_conv_branch_profile_yolo11n_640.json}"
ALL_CSV="${ALL_CSV:-results/raw_csv/ncnn_conv_branch_profile_yolo11n_640_all.csv}"
SOURCE_MD="${SOURCE_MD:-docs/report/ncnn_conv_branch_source_timer_yolo11n_640.md}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_conv_branch_profile_summary.json}"
CSV="${CSV:-results/raw_csv/ncnn_conv_branch_profile_rows.csv}"
BRANCH_CSV="${BRANCH_CSV:-results/raw_csv/ncnn_conv_branch_profile_by_branch.csv}"
SHAPE_CSV="${SHAPE_CSV:-results/raw_csv/ncnn_conv_branch_profile_by_shape.csv}"
MD="${MD:-docs/report/ncnn_conv_branch_profile.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --input-bin) INPUT_BIN="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p \
  "$(dirname "$RAW_JSON")" "$(dirname "$SUMMARY_JSON")" "$(dirname "$ALL_CSV")" \
  "$(dirname "$SOURCE_MD")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" \
  "$(dirname "$BRANCH_CSV")" "$(dirname "$SHAPE_CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$RUNNER" ]]; then
  log_cmd "patch and build profiled ncnn with convolution branch timers"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/174_patch_ncnn_conv_branch_timers.sh"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/75_build_ncnn_profiled.sh"
fi

if [[ ! -x "$RUNNER" ]]; then
  echo "missing profiled runner: $RUNNER" >&2
  exit 3
fi

log_cmd "run source timer profile with convolution branch tags"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_source_timer_report.py" \
  --bench "$RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$INPUT_BIN" \
  --input-size "$IMGSZ" \
  --label "yolo11n_${IMGSZ}_conv_branch" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --raw-json "$RAW_JSON" \
  --summary-json "$SUMMARY_JSON" \
  --csv "$ALL_CSV" \
  --md "$SOURCE_MD"

log_cmd "summarize convolution branch profile"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_conv_branch_profile_report.py" \
  --summary-json "$SUMMARY_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --branch-csv "$BRANCH_CSV" \
  --shape-csv "$SHAPE_CSV" \
  --md "$MD"

echo "conv branch source summary: $SUMMARY_JSON"
echo "conv branch report: $MD"

