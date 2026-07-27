#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BENCH="${BENCH:-build/ncnn_runner/ffmpeg_video_io_bench}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
WIDTH="${WIDTH:-0}"
HEIGHT="${HEIGHT:-0}"
IMGSZ="${IMGSZ:-640}"
MAX_FRAMES="${MAX_FRAMES:-100}"
OUT_JSON="${OUT_JSON:-results/json/ffmpeg_video_io_bench.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ffmpeg_video_io_bench.csv}"
OUT_MD="${OUT_MD:-docs/report/ffmpeg_video_io_bench.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) BENCH="$2"; shift 2 ;;
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --width) WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_CSV")" "$(dirname "$OUT_MD")"

if [[ ! -x "$BENCH" ]]; then
  log_cmd "ffmpeg video io bench missing; build native runner first"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$WIDTH" -le 0 || "$HEIGHT" -le 0 ]]; then
  dims="$(ffprobe -v error -select_streams v:0 \
    -show_entries stream=width,height -of default=nw=1:nk=1 "$SOURCE_VIDEO" | tr '\n' ' ')"
  read -r WIDTH HEIGHT <<< "$dims"
fi

log_cmd "run linked FFmpeg video I/O bench"
"$BENCH" \
  --video "$SOURCE_VIDEO" \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --input-size "$IMGSZ" \
  --max-frames "$MAX_FRAMES" \
  > "$OUT_JSON"

log_cmd "write linked FFmpeg video I/O report"
"$PYTHON_BIN" "$ROOT/src/analysis/ffmpeg_video_io_report.py" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "ffmpeg video io json: $OUT_JSON"
echo "ffmpeg video io csv: $OUT_CSV"
echo "ffmpeg video io md: $OUT_MD"

