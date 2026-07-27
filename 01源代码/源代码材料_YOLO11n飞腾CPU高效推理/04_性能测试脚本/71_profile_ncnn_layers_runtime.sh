#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
IMGSZ="${IMGSZ:-640}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
INPUT_LIMIT="${INPUT_LIMIT:-1}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-1}"
WARMUP="${WARMUP:-1}"
MAX_LAYERS="${MAX_LAYERS:-0}"
EXTRACT_TYPE="${EXTRACT_TYPE:-1}"
FORCE_DUMP="${FORCE_DUMP:-0}"
RUNNER="${RUNNER:-build/ncnn_runner/ncnn_extract_profile}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_extract_profile_yolo11n_${IMGSZ}.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_extract_profile_yolo11n_${IMGSZ}.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_source_level_profile.md}"
STATIC_PROFILE="${STATIC_PROFILE:-results/json/ncnn_param_profile_yolo11n.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --input-limit) INPUT_LIMIT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-layers) MAX_LAYERS="$2"; shift 2 ;;
    --extract-type) EXTRACT_TYPE="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --static-profile) STATIC_PROFILE="$2"; shift 2 ;;
    --force-dump) FORCE_DUMP=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$FORCE_DUMP" == "1" || ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump NCNN input tensors for layer runtime profile"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$INPUT_LIMIT" \
    --frame-stride 1 \
    --imgsz "$IMGSZ"
fi

log_cmd "build NCNN runner with extract profiler"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run NCNN cumulative extract profile"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_extract_profile_report.py" \
  --runner "$RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --input-size "$IMGSZ" \
  --input-limit "$INPUT_LIMIT" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --extract-type "$EXTRACT_TYPE" \
  --max-layers "$MAX_LAYERS" \
  --static-profile "$STATIC_PROFILE" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "layer runtime json: $OUT_JSON"
echo "layer runtime csv: $OUT_CSV"
echo "layer runtime md: $OUT_MD"

