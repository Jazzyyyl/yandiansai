#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
DRAW="${DRAW:-1}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
VIDEO_READER="${VIDEO_READER:-pipe}"
PREPROCESS_VARIANT="${PREPROCESS_VARIANT:-current_scalar}"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_VIDEO_RUNNER="${BASE_VIDEO_RUNNER:-$BASE_RUNNER_BUILD/ncnn_video_e2e}"

CAND_VARIANT="${CAND_VARIANT:-gemm_n88_top1_output}"
CAND_NCNN_ROOT="${CAND_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_${CAND_VARIANT}}"
CAND_NCNN_BUILD="${CAND_NCNN_BUILD:-$CAND_NCNN_ROOT/build-cpu}"
CAND_RUNNER_BUILD="${CAND_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_${CAND_VARIANT}}"
CAND_VIDEO_RUNNER="${CAND_VIDEO_RUNNER:-$CAND_RUNNER_BUILD/ncnn_video_e2e}"

BASE_JSON="${BASE_JSON:-results/json/ncnn_winograd_n88_video_baseline.json}"
BASE_CSV="${BASE_CSV:-results/raw_csv/ncnn_winograd_n88_video_baseline.csv}"
BASE_MD="${BASE_MD:-docs/report/ncnn_winograd_n88_video_baseline.md}"
BASE_OUTPUT_VIDEO="${BASE_OUTPUT_VIDEO:-videos/output/ncnn_winograd_n88_video_baseline.mp4}"

CAND_JSON="${CAND_JSON:-results/json/ncnn_winograd_n88_video_candidate.json}"
CAND_CSV="${CAND_CSV:-results/raw_csv/ncnn_winograd_n88_video_candidate.csv}"
CAND_MD="${CAND_MD:-docs/report/ncnn_winograd_n88_video_candidate.md}"
CAND_OUTPUT_VIDEO="${CAND_OUTPUT_VIDEO:-videos/output/ncnn_winograd_n88_video_candidate.mp4}"

OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_n88_video_gate.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_winograd_n88_video_gate.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_winograd_n88_video_gate.md}"
TENSOR_GATE_JSON="${TENSOR_GATE_JSON:-results/json/ncnn_winograd_gemm_n88_top1_output_gate.json}"

log_cmd "build baseline native video runner"
NCNN_ROOT="$BASE_NCNN_ROOT" \
NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
BUILD_DIR="$BASE_RUNNER_BUILD" \
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

if [[ ! -x "$CAND_VIDEO_RUNNER" ]]; then
  log_cmd "build n88 candidate runner via tensor gate script"
  VARIANT="$CAND_VARIANT" \
  CAND_NCNN_ROOT="$CAND_NCNN_ROOT" \
  CAND_NCNN_BUILD="$CAND_NCNN_BUILD" \
  CAND_RUNNER_BUILD="$CAND_RUNNER_BUILD" \
  APPLY_BLOCKED=1 \
  APPLY_TILE=1 \
  PRESET=n88_top1 \
  WARMUP=1 \
  RUNS=1 \
  BUILD=1 \
  bash "$ROOT/scripts/206_run_ncnn_winograd_output_fastpath_gate.sh"
fi

if [[ ! -x "$BASE_VIDEO_RUNNER" || ! -x "$CAND_VIDEO_RUNNER" ]]; then
  echo "missing baseline or candidate video runner" >&2
  exit 3
fi

log_cmd "run baseline native video E2E"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$BASE_VIDEO_RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$SOURCE_VIDEO" \
  --output-video "$BASE_OUTPUT_VIDEO" \
  --output-profile out0_baseline \
  --preprocess-variant "$PREPROCESS_VARIANT" \
  --video-reader-list "$VIDEO_READER" \
  --input-size "$IMGSZ" \
  --threads-list "$THREADS" \
  --packing-list "$PACKING" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw "$DRAW" \
  --json "$BASE_JSON" \
  --csv "$BASE_CSV" \
  --md "$BASE_MD"

log_cmd "run n88 candidate native video E2E"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$CAND_VIDEO_RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$SOURCE_VIDEO" \
  --output-video "$CAND_OUTPUT_VIDEO" \
  --output-profile out0_baseline \
  --preprocess-variant "$PREPROCESS_VARIANT" \
  --video-reader-list "$VIDEO_READER" \
  --input-size "$IMGSZ" \
  --threads-list "$THREADS" \
  --packing-list "$PACKING" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw "$DRAW" \
  --json "$CAND_JSON" \
  --csv "$CAND_CSV" \
  --md "$CAND_MD"

log_cmd "summarize n88 video E2E gate"
"$PYTHON_BIN" "$ROOT/src/analysis/winograd_n88_video_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$CAND_JSON" \
  --tensor-gate-json "$TENSOR_GATE_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "n88 video gate json: $OUT_JSON"
echo "n88 video gate csv: $OUT_CSV"
echo "n88 video gate md: $OUT_MD"

