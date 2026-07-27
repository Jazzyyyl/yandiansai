#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

# Test whether the Direction-1 Winograd-N88 source patch transfers to the
# 576 size-specific NCNN speed profile.

SIZE="${SIZE:-576}"
VARIANT="${VARIANT:-gemm_n88_top1_output_img${SIZE}}"
CAND_VARIANT="${CAND_VARIANT:-gemm_n88_top1_output}"
RUN_VIDEO="${RUN_VIDEO:-0}"

PARAM="${PARAM:-models/ncnn/size_specific/yolo11n_${SIZE}_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/size_specific/yolo11n_${SIZE}_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors_img${SIZE}.bin}"
INPUT_META="${INPUT_META:-results/json/ncnn_video_input_tensors_img${SIZE}.json}"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
CAND_NCNN_ROOT="${CAND_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_${CAND_VARIANT}}"
CAND_NCNN_BUILD="${CAND_NCNN_BUILD:-$CAND_NCNN_ROOT/build-cpu}"
CAND_RUNNER_BUILD="${CAND_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_${CAND_VARIANT}}"

THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-10}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.015}"

OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_${VARIANT}_gate.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_winograd_${VARIANT}_gate.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_winograd_${VARIANT}_gate.md}"

if [[ ! -f "$PARAM" || ! -f "$BIN" ]]; then
  echo "missing size-specific NCNN model: $PARAM / $BIN" >&2
  echo "Run: PYTHON_BIN=~/project_venv/.venv/bin/python DO_VALIDATE=0 DO_E2E=0 SIZES=$SIZE bash scripts/48_run_size_specific_ncnn.sh" >&2
  exit 2
fi

if [[ ! -f "$INPUT_BIN" || ! -f "$INPUT_META" ]]; then
  log_cmd "dump missing size-specific input tensors size=$SIZE"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}" \
    --out-bin "$INPUT_BIN" \
    --json "$INPUT_META" \
    --limit "${TENSOR_LIMIT:-100}" \
    --frame-stride "${FRAME_STRIDE:-1}" \
    --imgsz "$SIZE"
fi

log_cmd "run tensor gate for Winograd-N88 on size=$SIZE"
VARIANT="$VARIANT" \
BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
CAND_NCNN_ROOT="$CAND_NCNN_ROOT" \
CAND_NCNN_BUILD="$CAND_NCNN_BUILD" \
CAND_RUNNER_BUILD="$CAND_RUNNER_BUILD" \
PARAM="$PARAM" \
BIN="$BIN" \
INPUT_BIN="$INPUT_BIN" \
IMGSZ="$SIZE" \
THREADS="$THREADS" \
PACKING="$PACKING" \
WARMUP="$WARMUP" \
RUNS="$RUNS" \
APPLY_BLOCKED=1 \
APPLY_TILE=1 \
PRESET=n88_top1 \
GATE_SPEEDUP="$GATE_SPEEDUP" \
OUT_JSON="$OUT_JSON" \
CSV="$OUT_CSV" \
MD="$OUT_MD" \
bash "$ROOT/scripts/206_run_ncnn_winograd_output_fastpath_gate.sh"

if [[ "$RUN_VIDEO" == "1" ]]; then
  log_cmd "run native video transfer gate for Winograd-N88 on size=$SIZE"
  TENSOR_GATE_JSON_FOR_VIDEO="$OUT_JSON"
  PARAM="$PARAM" \
  BIN="$BIN" \
  IMGSZ="$SIZE" \
  THREADS="$THREADS" \
  PACKING="$PACKING" \
  WARMUP="${VIDEO_WARMUP:-2}" \
  MAX_FRAMES="${MAX_FRAMES:-100}" \
  DRAW="${DRAW:-1}" \
  CAND_VARIANT="$CAND_VARIANT" \
  CAND_NCNN_ROOT="$CAND_NCNN_ROOT" \
  CAND_NCNN_BUILD="$CAND_NCNN_BUILD" \
  CAND_RUNNER_BUILD="$CAND_RUNNER_BUILD" \
  BASE_JSON="results/json/ncnn_winograd_n88_img${SIZE}_video_baseline.json" \
  BASE_CSV="results/raw_csv/ncnn_winograd_n88_img${SIZE}_video_baseline.csv" \
  BASE_MD="docs/report/ncnn_winograd_n88_img${SIZE}_video_baseline.md" \
  BASE_OUTPUT_VIDEO="videos/output/ncnn_winograd_n88_img${SIZE}_video_baseline.mp4" \
  CAND_JSON="results/json/ncnn_winograd_n88_img${SIZE}_video_candidate.json" \
  CAND_CSV="results/raw_csv/ncnn_winograd_n88_img${SIZE}_video_candidate.csv" \
  CAND_MD="docs/report/ncnn_winograd_n88_img${SIZE}_video_candidate.md" \
  CAND_OUTPUT_VIDEO="videos/output/ncnn_winograd_n88_img${SIZE}_video_candidate.mp4" \
  OUT_JSON="results/json/ncnn_winograd_n88_img${SIZE}_video_gate.json" \
  OUT_CSV="results/raw_csv/ncnn_winograd_n88_img${SIZE}_video_gate.csv" \
  OUT_MD="docs/report/ncnn_winograd_n88_img${SIZE}_video_gate.md" \
  TENSOR_GATE_JSON="$TENSOR_GATE_JSON_FOR_VIDEO" \
  bash "$ROOT/scripts/208_run_ncnn_winograd_n88_video_gate.sh"
fi

echo "Winograd-N88 img${SIZE} tensor gate: $OUT_MD"

