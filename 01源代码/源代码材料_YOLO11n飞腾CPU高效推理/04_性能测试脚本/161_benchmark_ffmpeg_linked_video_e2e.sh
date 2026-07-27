#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
OUTPUT_VIDEO="${OUTPUT_VIDEO:-videos/output/ffmpeg_linked_video_e2e_gate.mp4}"
PREPROCESS_VARIANT="${PREPROCESS_VARIANT:-precompute_map_reuse_pad}"
VIDEO_READER_LIST="${VIDEO_READER_LIST:-pipe,ffmpeg_linked}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
MAX_FRAMES="${MAX_FRAMES:-80}"
DRAW="${DRAW:-1}"
OUT_JSON="${OUT_JSON:-results/json/ffmpeg_linked_video_e2e_gate.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ffmpeg_linked_video_e2e_gate.csv}"
OUT_MD="${OUT_MD:-docs/report/ffmpeg_linked_video_e2e_gate.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --output-video) OUTPUT_VIDEO="$2"; shift 2 ;;
    --preprocess-variant) PREPROCESS_VARIANT="$2"; shift 2 ;;
    --video-reader-list) VIDEO_READER_LIST="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --draw) DRAW="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

bash "$ROOT/scripts/63_benchmark_native_video_e2e.sh" \
  --source-video "$SOURCE_VIDEO" \
  --output-video "$OUTPUT_VIDEO" \
  --preprocess-variant "$PREPROCESS_VARIANT" \
  --video-reader-list "$VIDEO_READER_LIST" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --max-frames "$MAX_FRAMES" \
  --draw "$DRAW" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "ffmpeg linked video e2e json: $OUT_JSON"
echo "ffmpeg linked video e2e csv: $OUT_CSV"
echo "ffmpeg linked video e2e md: $OUT_MD"

