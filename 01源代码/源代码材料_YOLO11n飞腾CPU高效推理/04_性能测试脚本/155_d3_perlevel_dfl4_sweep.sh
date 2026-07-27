#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
PREFIX="${PREFIX:-d3_perlevel_dfl4_sweep}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
CONSISTENCY_WARMUP="${CONSISTENCY_WARMUP:-1}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DFL_REGMAX="${DFL_REGMAX:-12}"
PERLEVEL_BOX_OUTPUTS="${PERLEVEL_BOX_OUTPUTS:-300,326,352}"
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"
MIN_PASS_LIST="${MIN_PASS_LIST:-1,2,3,4}"
RUN_CONSISTENCY="${RUN_CONSISTENCY:-1}"

run_consistency() {
  local label="$1"
  local pred_json="results/json/${PREFIX}_${label}_tail_consistency_predict.json"
  local out_json="results/json/${PREFIX}_${label}_tail_consistency.json"
  local out_csv="results/raw_csv/${PREFIX}_${label}_tail_consistency.csv"
  local out_md="docs/report/${PREFIX}_${label}_tail_consistency.md"
  if [[ "$RUN_CONSISTENCY" != "1" ]]; then
    return
  fi
  PRED_JSON="$pred_json" \
  OUT_JSON="$out_json" \
  OUT_CSV="$out_csv" \
  OUT_MD="$out_md" \
  WARMUP="$CONSISTENCY_WARMUP" \
  PARAM="$PARAM" \
  BIN="$BIN" \
  TENSOR_BIN="$TENSOR_BIN" \
  TENSOR_JSON="$TENSOR_JSON" \
  IMGSZ="$IMGSZ" \
  THREADS="$THREADS" \
  PACKING="$PACKING" \
  CONF="$CONF" \
  IOU="$IOU" \
  MAX_KEEP="$MAX_KEEP" \
  DFL_REGMAX="$DFL_REGMAX" \
  PERLEVEL_BOX_OUTPUTS="$PERLEVEL_BOX_OUTPUTS" \
  PERLEVEL_CLS_OUTPUTS="$PERLEVEL_CLS_OUTPUTS" \
  PERLEVEL_STRIDES="$PERLEVEL_STRIDES" \
  PERLEVEL_RP_RANGES="$PERLEVEL_RP_RANGES" \
  bash "$ROOT/scripts/145_d3_perlevel_tail_consistency.sh"
}

run_tensor_e2e() {
  local label="$1"
  "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    --param "$PARAM" \
    --bin "$BIN" \
    --input-bin "$TENSOR_BIN" \
    --meta-json "$TENSOR_JSON" \
    --output-profile perlevel_tail_fast \
    --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS" \
    --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
    --perlevel-strides "$PERLEVEL_STRIDES" \
    --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
    --dfl-layout coord_bin \
    --dfl-regmax "$DFL_REGMAX" \
    --input-size "$IMGSZ" \
    --threads-list "$THREADS" \
    --packing-list "$PACKING" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --conf "$CONF" \
    --iou "$IOU" \
    --max-keep "$MAX_KEEP" \
    --json "results/json/${PREFIX}_${label}_tensor_e2e.json" \
    --csv "results/raw_csv/${PREFIX}_${label}_tensor_e2e.csv" \
    --md "docs/report/${PREFIX}_${label}_tensor_e2e.md"
}

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "baseline per-level block4"
unset PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL
unset PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS
unset PHYTIUM_ENABLE_ANCHOR_BLOCK8
run_consistency "baseline_block4"
run_tensor_e2e "baseline_block4"

IFS=',' read -r -a min_pass_values <<< "$MIN_PASS_LIST"
for min_pass in "${min_pass_values[@]}"; do
  min_pass="${min_pass//[[:space:]]/}"
  [[ -n "$min_pass" ]] || continue
  log_cmd "per-level DFL4 min_pass=${min_pass}"
  export PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL=1
  export PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS="$min_pass"
  unset PHYTIUM_ENABLE_ANCHOR_BLOCK8
  run_consistency "dfl4_min${min_pass}"
  run_tensor_e2e "dfl4_min${min_pass}"
done

unset PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL
unset PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS
unset PHYTIUM_ENABLE_ANCHOR_BLOCK8

log_cmd "summarize DFL4 sweep"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_dfl4_sweep_report.py" \
  --prefix "$PREFIX" \
  --json "results/json/${PREFIX}_summary.json" \
  --csv "results/raw_csv/${PREFIX}_summary.csv" \
  --md "docs/report/${PREFIX}_summary.md"

echo "D3 per-level DFL4 sweep report: docs/report/${PREFIX}_summary.md"

