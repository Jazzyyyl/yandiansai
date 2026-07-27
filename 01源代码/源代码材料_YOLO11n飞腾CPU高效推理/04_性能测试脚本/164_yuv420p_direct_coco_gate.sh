#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
IMGSZ="${IMGSZ:-640}"
LIMIT="${LIMIT:-0}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.70}"
MAX_KEEP="${MAX_KEEP:-300}"
TAG="${TAG:-yuv420p_coco500_img${IMGSZ}}"
MODEL_DIR="${MODEL_DIR:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
PARAM="${PARAM:-$MODEL_DIR/model.ncnn.param}"
BIN="${BIN:-$MODEL_DIR/model.ncnn.bin}"

BASE_TENSOR_BIN="results/ablation/${TAG}_bgr_tensors.bin"
BASE_TENSOR_JSON="results/json/${TAG}_bgr_tensors.json"
BASE_PRED_JSON="results/json/${TAG}_bgr_predict.json"
CAND_TENSOR_BIN="results/ablation/${TAG}_yuv420p_tensors.bin"
CAND_TENSOR_JSON="results/json/${TAG}_yuv420p_tensors.json"
CAND_PRED_JSON="results/json/${TAG}_yuv420p_predict.json"
OUT_JSON="results/json/${TAG}_gate.json"
OUT_CSV="results/raw_csv/${TAG}_gate.csv"
OUT_MD="docs/report/${TAG}_gate.md"

mkdir -p results/ablation results/json results/raw_csv docs/report

if [[ ! -x "$ROOT/build/ncnn_runner/ncnn_tail_decode_predict" ]]; then
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

echo "=== dump baseline BGR tensors ==="
"$PYTHON_BIN" "$ROOT/src/analysis/dump_coco_ncnn_tensors.py" \
  --data "$DATA" \
  --limit "$LIMIT" \
  --imgsz "$IMGSZ" \
  --preprocess bgr_letterbox \
  --out-bin "$BASE_TENSOR_BIN" \
  --json "$BASE_TENSOR_JSON"

echo "=== dump candidate YUV420p-direct tensors ==="
"$PYTHON_BIN" "$ROOT/src/analysis/dump_coco_ncnn_tensors.py" \
  --data "$DATA" \
  --limit "$LIMIT" \
  --imgsz "$IMGSZ" \
  --preprocess yuv420p_direct_nearest_uv \
  --out-bin "$CAND_TENSOR_BIN" \
  --json "$CAND_TENSOR_JSON"

echo "=== predict baseline tensors ==="
"$ROOT/build/ncnn_runner/ncnn_tail_decode_predict" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$BASE_TENSOR_BIN" \
  --meta-json "$BASE_TENSOR_JSON" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --json "$BASE_PRED_JSON"

echo "=== predict candidate tensors ==="
"$ROOT/build/ncnn_runner/ncnn_tail_decode_predict" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$CAND_TENSOR_BIN" \
  --meta-json "$CAND_TENSOR_JSON" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --json "$CAND_PRED_JSON"

echo "=== evaluate YUV420p direct COCO gate ==="
"$PYTHON_BIN" "$ROOT/src/analysis/yuv420p_coco_gate.py" \
  --data "$DATA" \
  --baseline-pred-json "$BASE_PRED_JSON" \
  --candidate-pred-json "$CAND_PRED_JSON" \
  --baseline-tensor-json "$BASE_TENSOR_JSON" \
  --candidate-tensor-json "$CAND_TENSOR_JSON" \
  --baseline-coco-json "results/json/${TAG}_bgr_coco_predictions.json" \
  --candidate-coco-json "results/json/${TAG}_yuv420p_coco_predictions.json" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "yuv420p direct coco gate json: $OUT_JSON"
echo "yuv420p direct coco gate md: $OUT_MD"

