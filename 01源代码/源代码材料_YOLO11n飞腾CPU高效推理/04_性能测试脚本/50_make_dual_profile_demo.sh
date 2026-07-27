#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE="${SOURCE:-videos/input/contest_desc_demo_150.mp4}"
MAX_FRAMES="${MAX_FRAMES:-100}"
THREADS="${THREADS:-8}"
WARMUP="${WARMUP:-3}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
ACCURACY_MODEL="${ACCURACY_MODEL:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
SPEED_MODEL="${SPEED_MODEL:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model}"
OUT_DIR="${OUT_DIR:-videos/output/final_dual_profile}"
JSON_DIR="${JSON_DIR:-results/json}"
CSV_DIR="${CSV_DIR:-results/raw_csv}"
REPORT_JSON="${REPORT_JSON:-results/json/dual_profile_demo_summary.json}"
REPORT_MD="${REPORT_MD:-docs/report/dual_profile_demo.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --accuracy-model) ACCURACY_MODEL="$2"; shift 2 ;;
    --speed-model) SPEED_MODEL="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --json-dir) JSON_DIR="$2"; shift 2 ;;
    --csv-dir) CSV_DIR="$2"; shift 2 ;;
    --report-json) REPORT_JSON="$2"; shift 2 ;;
    --report-md) REPORT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR" "$JSON_DIR" "$CSV_DIR"

ACCURACY_VIDEO="$OUT_DIR/final_demo_accuracy_640.mp4"
SPEED_VIDEO="$OUT_DIR/final_demo_speed_576.mp4"
ACCURACY_JSON="$JSON_DIR/final_demo_accuracy_640.json"
SPEED_JSON="$JSON_DIR/final_demo_speed_576.json"
ACCURACY_CSV="$CSV_DIR/final_demo_accuracy_640.csv"
SPEED_CSV="$CSV_DIR/final_demo_speed_576.csv"

log_cmd "make accuracy-profile demo video"
"$PYTHON_BIN" "$ROOT/src/pipeline/video_pipeline.py" \
  --engine ncnn \
  --model "$ACCURACY_MODEL" \
  --source "$SOURCE" \
  --imgsz 640 \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --csv "$ACCURACY_CSV" \
  --json "$ACCURACY_JSON" \
  --save-annotated "$ACCURACY_VIDEO"

log_cmd "make speed-profile demo video"
"$PYTHON_BIN" "$ROOT/src/pipeline/video_pipeline.py" \
  --engine ncnn \
  --model "$SPEED_MODEL" \
  --source "$SOURCE" \
  --imgsz 576 \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --csv "$SPEED_CSV" \
  --json "$SPEED_JSON" \
  --save-annotated "$SPEED_VIDEO"

"$PYTHON_BIN" "$ROOT/src/analysis/dual_profile_demo_report.py" \
  --accuracy-json "$ACCURACY_JSON" \
  --speed-json "$SPEED_JSON" \
  --accuracy-video "$ACCURACY_VIDEO" \
  --speed-video "$SPEED_VIDEO" \
  --json "$REPORT_JSON" \
  --md "$REPORT_MD"

echo "accuracy demo video: $ACCURACY_VIDEO"
echo "speed demo video: $SPEED_VIDEO"
echo "dual demo report: $REPORT_MD"

