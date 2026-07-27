#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
OUTPUT="${OUTPUT:-}"
OUTPUT_PROFILE="${OUTPUT_PROFILE:-out0_baseline}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"
DFL_REGMAX="${DFL_REGMAX:-0}"
DFL_RP_RANGE="${DFL_RP_RANGE:-0}"
DFL_CENTERS="${DFL_CENTERS:-}"
IMGSZ="${IMGSZ:-640}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
THREADS_LIST="${THREADS_LIST:-1,2,4,6,8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
FORCE_DUMP="${FORCE_DUMP:-0}"
OUT_JSON="${OUT_JSON:-results/json/native_ncnn_tensor_e2e_yolo11n.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/native_ncnn_tensor_e2e_yolo11n.csv}"
OUT_MD="${OUT_MD:-docs/report/native_ncnn_e2e.md}"
WRAPPER_CSV="${WRAPPER_CSV:-results/raw_csv/video_benchmark_real_100f.csv}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --output-profile) OUTPUT_PROFILE="$2"; shift 2 ;;
    --dfl-layout) DFL_LAYOUT="$2"; shift 2 ;;
    --dfl-regmax) DFL_REGMAX="$2"; shift 2 ;;
    --dfl-rp-range) DFL_RP_RANGE="$2"; shift 2 ;;
    --dfl-centers) DFL_CENTERS="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --frame-stride) FRAME_STRIDE="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --wrapper-csv) WRAPPER_CSV="$2"; shift 2 ;;
    --force-dump) FORCE_DUMP=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$FORCE_DUMP" == "1" || ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump native NCNN input tensors from $SOURCE_VIDEO"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --frame-stride "$FRAME_STRIDE" \
    --imgsz "$IMGSZ"
else
  log_cmd "reuse tensor bin: $TENSOR_BIN"
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run native NCNN tensor E2E matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --output "$OUTPUT" \
  --output-profile "$OUTPUT_PROFILE" \
  --dfl-layout "$DFL_LAYOUT" \
  --dfl-regmax "$DFL_REGMAX" \
  --dfl-rp-range "$DFL_RP_RANGE" \
  --dfl-centers "$DFL_CENTERS" \
  --input-size "$IMGSZ" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --wrapper-csv "$WRAPPER_CSV" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "native tensor e2e json: $OUT_JSON"
echo "native tensor e2e csv: $OUT_CSV"
echo "native tensor e2e md: $OUT_MD"

