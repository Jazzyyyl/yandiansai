#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_tail_decode_predict}"
PARAM="${PARAM:-models/ncnn/d3_trained_regmax/d3_decodeaware9_ft20_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3_trained_regmax/d3_decodeaware9_ft20_img576_ncnn_model/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DFL_CENTERS="${DFL_CENTERS:-}"
DFL_REGMAX="${DFL_REGMAX:-12}"
PRED_JSON="${PRED_JSON:-results/json/d3_decodeaware9_tail301_predict.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_decodeaware9_tail301_consistency.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_decodeaware9_tail301_consistency.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_decodeaware9_tail301_consistency.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --dfl-regmax) DFL_REGMAX="$2"; shift 2 ;;
    --dfl-centers) DFL_CENTERS="$2"; shift 2 ;;
    --pred-json) PRED_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "export DecodeAware9 out0/tail301 predictions"
"$RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --json "$PRED_JSON" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --dfl-layout coord_bin \
  --dfl-regmax "$DFL_REGMAX" \
  --dfl-centers "$DFL_CENTERS"

log_cmd "analyze DecodeAware9 tail301 prediction consistency"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_tail301_prediction_consistency.py" \
  --pred-json "$PRED_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 DecodeAware tail301 predictions: $PRED_JSON"
echo "D3 DecodeAware tail301 consistency json: $OUT_JSON"
echo "D3 DecodeAware tail301 consistency csv: $OUT_CSV"
echo "D3 DecodeAware tail301 consistency md: $OUT_MD"

