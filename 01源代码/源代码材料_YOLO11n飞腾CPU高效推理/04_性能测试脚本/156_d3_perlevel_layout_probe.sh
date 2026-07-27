#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
PREFIX="${PREFIX:-d3_perlevel_layout_probe}"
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
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"
RUN_CONSISTENCY="${RUN_CONSISTENCY:-1}"

run_case() {
  local label="$1"
  local box_outputs="$2"
  local dfl_layout="$3"
  if [[ "$RUN_CONSISTENCY" == "1" ]]; then
    PRED_JSON="results/json/${PREFIX}_${label}_tail_consistency_predict.json" \
    OUT_JSON="results/json/${PREFIX}_${label}_tail_consistency.json" \
    OUT_CSV="results/raw_csv/${PREFIX}_${label}_tail_consistency.csv" \
    OUT_MD="docs/report/${PREFIX}_${label}_tail_consistency.md" \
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
    DFL_LAYOUT="$dfl_layout" \
    PERLEVEL_BOX_OUTPUTS="$box_outputs" \
    PERLEVEL_CLS_OUTPUTS="$PERLEVEL_CLS_OUTPUTS" \
    PERLEVEL_STRIDES="$PERLEVEL_STRIDES" \
    PERLEVEL_RP_RANGES="$PERLEVEL_RP_RANGES" \
    bash "$ROOT/scripts/145_d3_perlevel_tail_consistency.sh"
  fi

  "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    --param "$PARAM" \
    --bin "$BIN" \
    --input-bin "$TENSOR_BIN" \
    --meta-json "$TENSOR_JSON" \
    --output-profile perlevel_tail_fast \
    --perlevel-box-outputs "$box_outputs" \
    --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
    --perlevel-strides "$PERLEVEL_STRIDES" \
    --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
    --dfl-layout "$dfl_layout" \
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

log_cmd "layout probe: raw coord_bin"
unset PHYTIUM_ENABLE_ANCHOR_BLOCK8
unset PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL
unset PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS
run_case "raw_coordbin" "300,326,352" "coord_bin"

log_cmd "layout probe: reshape-only coord_bin 3D"
unset PHYTIUM_ENABLE_ANCHOR_BLOCK8
unset PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL
unset PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS
run_case "reshape_coordbin3d" "306,332,358" "coord_bin"

log_cmd "layout probe: permuted bin_coord"
unset PHYTIUM_ENABLE_ANCHOR_BLOCK8
unset PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL
unset PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS
run_case "permuted_bincoord" "307,333,359" "bin_coord"

log_cmd "summarize layout probe"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_layout_probe_report.py" \
  --prefix "$PREFIX" \
  --json "results/json/${PREFIX}_summary.json" \
  --csv "results/raw_csv/${PREFIX}_summary.csv" \
  --md "docs/report/${PREFIX}_summary.md"

echo "D3 per-level layout probe report: docs/report/${PREFIX}_summary.md"

