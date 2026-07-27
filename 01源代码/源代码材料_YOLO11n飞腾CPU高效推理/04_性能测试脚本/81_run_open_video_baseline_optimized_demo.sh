#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

VIDEO="${VIDEO:-$ROOT/videos/input/open_source/hanoi_traffic.ogv}"
MAX_FRAMES="${MAX_FRAMES:-150}"
THREADS="${THREADS:-8}"
IMGSZ="${IMGSZ:-640}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
OUT_DIR="$ROOT/videos/output/open_source_demo"
mkdir -p "$OUT_DIR" "$ROOT/results/json" "$ROOT/results/raw_csv"

if [[ ! -f "$VIDEO" ]]; then
  echo "Input video missing, trying to download Wikimedia Commons File:Hanoi traffic.ogv ..."
  mkdir -p "$(dirname "$VIDEO")"
  URL="https://upload.wikimedia.org/wikipedia/commons/c/c4/Hanoi_traffic.ogv"
  if command -v curl >/dev/null 2>&1; then
    curl -L "$URL" -o "$VIDEO"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$VIDEO" "$URL"
  else
    echo "Missing input video and neither curl nor wget is available: $VIDEO" >&2
    echo "Run scripts/80_prepare_open_video_demo.ps1 on Windows, then copy the video to this path." >&2
    exit 2
  fi
  cat > "$(dirname "$VIDEO")/hanoi_traffic_provenance.md" <<'EOF'
# Open Video Provenance: Hanoi traffic

- File: videos/input/open_source/hanoi_traffic.ogv
- Source page: https://commons.wikimedia.org/wiki/File:Hanoi_traffic.ogv
- Direct URL: https://upload.wikimedia.org/wikipedia/commons/c/c4/Hanoi_traffic.ogv
- Author: Nick Nguyen
- License: CC BY-SA 2.0
- License URL: https://creativecommons.org/licenses/by-sa/2.0
- Use in this project: baseline-vs-optimized CPU-only YOLO11n demo comparison.
EOF
fi

BASE_JSON="$ROOT/results/json/open_video_hanoi_yolo11n_pytorch_baseline.json"
BASE_CSV="$ROOT/results/raw_csv/open_video_hanoi_yolo11n_pytorch_baseline.csv"
BASE_MP4="$OUT_DIR/hanoi_yolo11n_pytorch_baseline_annotated.mp4"

OPT_JSON="$ROOT/results/json/open_video_hanoi_yolo11n_ncnn640_optimized.json"
OPT_CSV="$ROOT/results/raw_csv/open_video_hanoi_yolo11n_ncnn640_optimized.csv"
OPT_MP4="$OUT_DIR/hanoi_yolo11n_ncnn640_optimized_annotated.mp4"

COMPARE_MP4="$OUT_DIR/hanoi_yolo11n_baseline_vs_ncnn640_timesync.mp4"
COMPARE_JSON="$ROOT/results/json/open_video_hanoi_baseline_vs_ncnn640_timesync.json"

echo "=== Baseline: YOLO11n PyTorch FP32 ==="
"$PYTHON_BIN" "$ROOT/src/pipeline/video_pipeline.py" \
  --engine pytorch \
  --model "$ROOT/models/raw/yolo11n.pt" \
  --source "$VIDEO" \
  --imgsz "$IMGSZ" \
  --threads "$THREADS" \
  --warmup 1 \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --csv "$BASE_CSV" \
  --json "$BASE_JSON" \
  --save-annotated "$BASE_MP4"

echo "=== Optimized: YOLO11n NCNN FP32 640 ==="
"$PYTHON_BIN" "$ROOT/src/pipeline/video_pipeline.py" \
  --engine ncnn \
  --model "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model" \
  --source "$VIDEO" \
  --imgsz "$IMGSZ" \
  --threads "$THREADS" \
  --warmup 1 \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --csv "$OPT_CSV" \
  --json "$OPT_JSON" \
  --save-annotated "$OPT_MP4"

echo "=== Build time-synchronized comparison ==="
"$PYTHON_BIN" "$ROOT/src/analysis/build_baseline_vs_optimized_video.py" \
  --source "$VIDEO" \
  --baseline-video "$BASE_MP4" \
  --optimized-video "$OPT_MP4" \
  --baseline-json "$BASE_JSON" \
  --optimized-json "$OPT_JSON" \
  --output "$COMPARE_MP4" \
  --json "$COMPARE_JSON" \
  --duration 18 \
  --output-fps 30

echo "BASELINE_JSON=$BASE_JSON"
echo "OPTIMIZED_JSON=$OPT_JSON"
echo "COMPARISON_VIDEO=$COMPARE_MP4"
echo "COMPARISON_JSON=$COMPARE_JSON"

