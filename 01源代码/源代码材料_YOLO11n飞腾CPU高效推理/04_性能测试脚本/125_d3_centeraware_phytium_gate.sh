#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_decodeaware9_centerpatched_traincenters_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_decodeaware9_centerpatched_traincenters_img576_ncnn_model/model.ncnn.bin}"
CENTERS="${CENTERS:-0 1 2 3 4 5 6 7 8 9 12 15}"
REGMAX="${REGMAX:-12}"
PREFIX="${PREFIX:-d3_centeraware_traincenters}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
VIDEO="${VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
RUNS="${RUNS:-3}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --centers) CENTERS="$2"; shift 2 ;;
    --regmax) REGMAX="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --video) VIDEO="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "center-aware out0/tail301 prediction consistency"
bash "$ROOT/scripts/123_d3_decodeaware_tail301_consistency.sh" \
  --param "$PARAM" \
  --bin "$BIN" \
  --tensor-bin "$TENSOR_BIN" \
  --tensor-json "$TENSOR_JSON" \
  --imgsz "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --dfl-regmax "$REGMAX" \
  --dfl-centers "$CENTERS" \
  --pred-json "results/json/${PREFIX}_tail301_predict.json" \
  --json "results/json/${PREFIX}_tail301_consistency.json" \
  --csv "results/raw_csv/${PREFIX}_tail301_consistency.csv" \
  --md "docs/report/${PREFIX}_tail301_consistency.md"

log_cmd "center-aware tensor E2E out0"
"$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --output-profile out0_baseline \
  --dfl-layout coord_bin \
  --dfl-regmax "$REGMAX" \
  --dfl-centers "$CENTERS" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  > "results/json/${PREFIX}_out0_tensor_e2e.json"

log_cmd "center-aware tensor E2E tail301"
"$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --output-profile tail301_fast \
  --dfl-layout coord_bin \
  --dfl-regmax "$REGMAX" \
  --dfl-centers "$CENTERS" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  > "results/json/${PREFIX}_tail301_tensor_e2e.json"

log_cmd "center-aware video E2E out0"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$VIDEO" \
  --output-profile out0_baseline \
  --output-video "videos/output/${PREFIX}_out0_video_e2e_100f.mp4" \
  --input-size "$IMGSZ" \
  --threads-list "$THREADS" \
  --packing-list "$PACKING" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw 0 \
  --dfl-layout coord_bin \
  --dfl-regmax "$REGMAX" \
  --dfl-centers "$CENTERS" \
  --json "results/json/${PREFIX}_out0_video_e2e_100f.json" \
  --csv "results/raw_csv/${PREFIX}_out0_video_e2e_100f.csv" \
  --md "docs/report/${PREFIX}_out0_video_e2e_100f.md"

log_cmd "center-aware video E2E tail301"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$VIDEO" \
  --output-profile tail301_fast \
  --output-video "videos/output/${PREFIX}_tail301_video_e2e_100f.mp4" \
  --input-size "$IMGSZ" \
  --threads-list "$THREADS" \
  --packing-list "$PACKING" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw 0 \
  --dfl-layout coord_bin \
  --dfl-regmax "$REGMAX" \
  --dfl-centers "$CENTERS" \
  --json "results/json/${PREFIX}_tail301_video_e2e_100f.json" \
  --csv "results/raw_csv/${PREFIX}_tail301_video_e2e_100f.csv" \
  --md "docs/report/${PREFIX}_tail301_video_e2e_100f.md"

echo "center-aware Phytium gate complete"

