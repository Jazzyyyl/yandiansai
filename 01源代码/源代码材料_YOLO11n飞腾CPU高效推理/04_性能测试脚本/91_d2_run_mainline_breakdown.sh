#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-640}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
MAX_FRAMES="${MAX_FRAMES:-100}"
WARMUP="${WARMUP:-1}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
OUTPUT_PROFILE="${OUTPUT_PROFILE:-tail301_fast}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"

log_cmd "run D2 mainline detector breakdown"
OUTPUT_PROFILE="$OUTPUT_PROFILE" DFL_LAYOUT="$DFL_LAYOUT" DRAW=0 \
SOURCE_VIDEO="$SOURCE_VIDEO" IMGSZ="$IMGSZ" THREADS_LIST="$THREADS_LIST" PACKING_LIST="$PACKING_LIST" \
MAX_FRAMES="$MAX_FRAMES" WARMUP="$WARMUP" CONF="$CONF" IOU="$IOU" MAX_KEEP="$MAX_KEEP" \
OUT_JSON="results/json/d2_mainline_breakdown_detector.json" \
OUT_CSV="results/raw_csv/d2_mainline_breakdown_detector.csv" \
OUT_MD="docs/report/d2_mainline_breakdown_detector.md" \
bash "$ROOT/scripts/63_benchmark_native_video_e2e.sh"

log_cmd "run D2 current preprocess microbenchmark"
SOURCE_VIDEO="$SOURCE_VIDEO" IMGSZ="$IMGSZ" MAX_FRAMES="$MAX_FRAMES" \
OUT_JSON="results/json/d2_preprocess_benchmark.json" \
OUT_MD="docs/report/d2_preprocess_benchmark.md" \
bash "$ROOT/scripts/90_d2_benchmark_preprocess.sh"

echo "d2 detector breakdown: docs/report/d2_mainline_breakdown_detector.md"
echo "d2 preprocess benchmark: docs/report/d2_preprocess_benchmark.md"

