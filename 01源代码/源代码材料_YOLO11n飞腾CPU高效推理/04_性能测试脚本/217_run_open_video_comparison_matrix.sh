#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

MAX_FRAMES="${MAX_FRAMES:-120}"
THREADS="${THREADS:-8}"
IMGSZ="${IMGSZ:-640}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
DURATION="${DURATION:-18}"
OUTPUT_FPS="${OUTPUT_FPS:-30}"
OUT_DIR="${OUT_DIR:-$ROOT/videos/output/open_source_demo}"
SUMMARY_JSON="${SUMMARY_JSON:-$ROOT/results/json/open_video_comparison_matrix.json}"
SUMMARY_CSV="${SUMMARY_CSV:-$ROOT/results/raw_csv/open_video_comparison_matrix.csv}"
SUMMARY_MD="${SUMMARY_MD:-$ROOT/docs/report/open_video_comparison_matrix.md}"

mkdir -p "$ROOT/videos/input/open_source" "$OUT_DIR" "$ROOT/results/json" "$ROOT/results/raw_csv" "$ROOT/docs/report"

run_scene() {
  local tag="$1"
  local file_name="$2"
  local url="$3"
  local page="$4"
  local attribution="$5"
  local video="$ROOT/videos/input/open_source/$file_name"

  echo "=== RUN_SCENE tag=$tag ==="
  TAG="$tag" \
  VIDEO="$video" \
  VIDEO_URL="$url" \
  SOURCE_PAGE="$page" \
  ATTRIBUTION="$attribution" \
  MAX_FRAMES="$MAX_FRAMES" \
  THREADS="$THREADS" \
  IMGSZ="$IMGSZ" \
  CONF="$CONF" \
  IOU="$IOU" \
  DURATION="$DURATION" \
  OUTPUT_FPS="$OUTPUT_FPS" \
  OUT_DIR="$OUT_DIR" \
    bash "$ROOT/scripts/216_run_open_video_comparison.sh"
}

SCENE_FILTER="${SCENE_FILTER:-all}"
should_run() {
  local tag="$1"
  [[ "$SCENE_FILTER" == "all" || ",$SCENE_FILTER," == *",$tag,"* ]]
}

run_if_selected() {
  local tag="$1"; shift
  if should_run "$tag"; then
    if ! run_scene "$tag" "$@"; then
      echo "SCENE_FAILED tag=$tag" >&2
      return 1
    fi
  else
    echo "SCENE_SKIPPED tag=$tag"
  fi
}

failures=0

run_if_selected \
  hanoi_traffic \
  hanoi_traffic.ogv \
  "https://upload.wikimedia.org/wikipedia/commons/c/c4/Hanoi_traffic.ogv" \
  "https://commons.wikimedia.org/wiki/File:Hanoi_traffic.ogv" \
  'Video: "Hanoi traffic" by Nick Nguyen, CC BY-SA 2.0, Wikimedia Commons' || failures=$((failures + 1))

run_if_selected \
  north_beach_roundabout \
  north_beach_roundabout.ogv \
  "https://upload.wikimedia.org/wikipedia/commons/c/c7/Contraflow_traffic_through_roundabout_on_North_Beach_Road.ogv" \
  "https://commons.wikimedia.org/wiki/File:Contraflow_traffic_through_roundabout_on_North_Beach_Road.ogv" \
  'Video: "Contraflow traffic through roundabout on North Beach Road" by Evad37, CC0, Wikimedia Commons' || failures=$((failures + 1))

run_if_selected \
  slovenska_street \
  slovenska_street.webm \
  "https://upload.wikimedia.org/wikipedia/commons/d/d5/Traffic_on_Slovenska_street.webm" \
  "https://commons.wikimedia.org/wiki/File:Traffic_on_Slovenska_street.webm" \
  'Video: "Traffic on Slovenska street" by Sounds of Changes, CC BY 3.0, Wikimedia Commons' || failures=$((failures + 1))

"$PYTHON_BIN" "$ROOT/src/analysis/summarize_open_video_comparison_matrix.py" \
  --tags hanoi_traffic,north_beach_roundabout,slovenska_street \
  --json-dir "$ROOT/results/json" \
  --video-dir "$OUT_DIR" \
  --out-json "$SUMMARY_JSON" \
  --out-csv "$SUMMARY_CSV" \
  --out-md "$SUMMARY_MD"

echo "SUMMARY_JSON=$SUMMARY_JSON"
echo "SUMMARY_CSV=$SUMMARY_CSV"
echo "SUMMARY_MD=$SUMMARY_MD"
echo "FAILURES=$failures"
exit "$failures"

