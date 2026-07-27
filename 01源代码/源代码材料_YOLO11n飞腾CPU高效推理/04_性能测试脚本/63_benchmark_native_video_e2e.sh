#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
OUTPUT_VIDEO="${OUTPUT_VIDEO:-videos/output/native_ncnn_video_e2e_yolo11n.mp4}"
OUTPUT_BLOB="${OUTPUT_BLOB:-}"
OUTPUT_PROFILE="${OUTPUT_PROFILE:-out0_baseline}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"
DFL_REGMAX="${DFL_REGMAX:-0}"
DFL_RP_RANGE="${DFL_RP_RANGE:-0}"
DFL_CENTERS="${DFL_CENTERS:-}"
PREPROCESS_VARIANT="${PREPROCESS_VARIANT:-current_scalar}"
VIDEO_READER_LIST="${VIDEO_READER_LIST:-pipe}"
IMGSZ="${IMGSZ:-640}"
WIDTH="${WIDTH:-0}"
HEIGHT="${HEIGHT:-0}"
FPS="${FPS:-0}"
THREADS_LIST="${THREADS_LIST:-4,8}"
PACKING_LIST="${PACKING_LIST:-1}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DRAW="${DRAW:-1}"
OUT_JSON="${OUT_JSON:-results/json/native_video_e2e_yolo11n_100f.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/native_video_e2e_yolo11n_100f.csv}"
OUT_MD="${OUT_MD:-docs/report/native_video_e2e.md}"
WRAPPER_CSV="${WRAPPER_CSV:-results/raw_csv/video_benchmark_real_100f.csv}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --output-video) OUTPUT_VIDEO="$2"; shift 2 ;;
    --output-blob) OUTPUT_BLOB="$2"; shift 2 ;;
    --output-profile) OUTPUT_PROFILE="$2"; shift 2 ;;
    --dfl-layout) DFL_LAYOUT="$2"; shift 2 ;;
    --dfl-regmax) DFL_REGMAX="$2"; shift 2 ;;
    --dfl-rp-range) DFL_RP_RANGE="$2"; shift 2 ;;
    --dfl-centers) DFL_CENTERS="$2"; shift 2 ;;
    --preprocess-variant) PREPROCESS_VARIANT="$2"; shift 2 ;;
    --video-reader-list) VIDEO_READER_LIST="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --width) WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --draw) DRAW="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --wrapper-csv) WRAPPER_CSV="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUTPUT_VIDEO")"

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run native NCNN full-video E2E matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$SOURCE_VIDEO" \
  --output-video "$OUTPUT_VIDEO" \
  --output-blob "$OUTPUT_BLOB" \
  --output-profile "$OUTPUT_PROFILE" \
  --dfl-layout "$DFL_LAYOUT" \
  --dfl-regmax "$DFL_REGMAX" \
  --dfl-rp-range "$DFL_RP_RANGE" \
  --dfl-centers "$DFL_CENTERS" \
  --preprocess-variant "$PREPROCESS_VARIANT" \
  --video-reader-list "$VIDEO_READER_LIST" \
  --input-size "$IMGSZ" \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --fps "$FPS" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw "$DRAW" \
  --wrapper-csv "$WRAPPER_CSV" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "native video e2e json: $OUT_JSON"
echo "native video e2e csv: $OUT_CSV"
echo "native video e2e md: $OUT_MD"
echo "native video e2e output: $OUTPUT_VIDEO"

