#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_tail_decode_predict}"
PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-576}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
FORCE_DUMP="${FORCE_DUMP:-0}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DFL_REGMAX="${DFL_REGMAX:-12}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"
PERLEVEL_BOX_OUTPUTS="${PERLEVEL_BOX_OUTPUTS:-300,326,352}"
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"
PRED_JSON="${PRED_JSON:-results/json/d3_perlevel_tail_consistency_predict.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_perlevel_tail_consistency.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_perlevel_tail_consistency.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_perlevel_tail_consistency.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --imgsz|--input-size) IMGSZ="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --force-dump) FORCE_DUMP="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --dfl-layout) DFL_LAYOUT="$2"; shift 2 ;;
    --dfl-regmax) DFL_REGMAX="$2"; shift 2 ;;
    --perlevel-box-outputs) PERLEVEL_BOX_OUTPUTS="$2"; shift 2 ;;
    --perlevel-cls-outputs) PERLEVEL_CLS_OUTPUTS="$2"; shift 2 ;;
    --perlevel-strides) PERLEVEL_STRIDES="$2"; shift 2 ;;
    --perlevel-rp-ranges) PERLEVEL_RP_RANGES="$2"; shift 2 ;;
    --pred-json) PRED_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$FORCE_DUMP" == "1" || ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump input tensors for per-level consistency"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --imgsz "$IMGSZ"
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "export out0 vs perlevel_tail_fast predictions"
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
  --fast-profile perlevel_tail_fast \
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS" \
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
  --perlevel-strides "$PERLEVEL_STRIDES" \
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
  --dfl-layout "$DFL_LAYOUT" \
  --dfl-regmax "$DFL_REGMAX"

log_cmd "analyze out0 vs perlevel_tail_fast prediction consistency"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_tail301_prediction_consistency.py" \
  --pred-json "$PRED_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 per-level multi-tail predictions: $PRED_JSON"
echo "D3 per-level multi-tail consistency json: $OUT_JSON"
echo "D3 per-level multi-tail consistency csv: $OUT_CSV"
echo "D3 per-level multi-tail consistency md: $OUT_MD"

