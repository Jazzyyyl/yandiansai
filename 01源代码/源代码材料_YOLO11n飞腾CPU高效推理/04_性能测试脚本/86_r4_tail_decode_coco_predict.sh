#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
IMGSZ="${IMGSZ:-640}"
LIMIT="${LIMIT:-20}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.70}"
MAX_KEEP="${MAX_KEEP:-300}"
TAG="${TAG:-r4_coco${LIMIT}_img${IMGSZ}}"

if [ "$IMGSZ" = "576" ]; then
  MODEL_DIR="${MODEL_DIR:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model}"
else
  MODEL_DIR="${MODEL_DIR:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
fi

PARAM="${PARAM:-$MODEL_DIR/model.ncnn.param}"
BIN="${BIN:-$MODEL_DIR/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/${TAG}_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/${TAG}_tensors.json}"
PRED_JSON="${PRED_JSON:-results/json/${TAG}_tail_decode_predict.json}"

log_cmd "dump COCO tensors: data=$DATA limit=$LIMIT imgsz=$IMGSZ"
"$PYTHON_BIN" "$ROOT/src/analysis/dump_coco_ncnn_tensors.py" \
  --data "$DATA" \
  --limit "$LIMIT" \
  --imgsz "$IMGSZ" \
  --out-bin "$TENSOR_BIN" \
  --json "$TENSOR_JSON"

log_cmd "build NCNN tail decode predictor"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run baseline-out0 vs fast-301 native prediction export"
"$ROOT/build/ncnn_runner/ncnn_tail_decode_predict" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --json "$PRED_JSON"

echo "tensor json: $TENSOR_JSON"
echo "prediction json: $PRED_JSON"

