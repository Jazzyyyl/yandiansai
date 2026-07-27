#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
IMGSZ="${IMGSZ:-640}"
LIMIT="${LIMIT:-20}"
TAG="${TAG:-r4_coco${LIMIT}_img${IMGSZ}}"

TENSOR_JSON="${TENSOR_JSON:-results/json/${TAG}_tensors.json}"
PRED_JSON="${PRED_JSON:-results/json/${TAG}_tail_decode_predict.json}"
BASELINE_COCO_JSON="${BASELINE_COCO_JSON:-results/json/${TAG}_baseline_coco_predictions.json}"
FAST_COCO_JSON="${FAST_COCO_JSON:-results/json/${TAG}_fast301_coco_predictions.json}"
OUT_JSON="${OUT_JSON:-results/json/${TAG}_tail_decode_coco_eval.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/r4_tail_decode_coco_eval.csv}"
OUT_MD="${OUT_MD:-docs/report/${TAG}_tail_decode_coco_accuracy.md}"

log_cmd "run COCOeval for baseline-out0 vs fast-301"
"$PYTHON_BIN" "$ROOT/src/analysis/r4_tail_decode_coco_eval.py" \
  --pred-json "$PRED_JSON" \
  --tensor-json "$TENSOR_JSON" \
  --data "$DATA" \
  --baseline-coco-json "$BASELINE_COCO_JSON" \
  --fast-coco-json "$FAST_COCO_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "eval json: $OUT_JSON"
echo "eval md: $OUT_MD"

