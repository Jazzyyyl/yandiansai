#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
IMGSZ="${IMGSZ:-576}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
MAX_FRAMES="${MAX_FRAMES:-100}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
FORCE_DUMP="${FORCE_DUMP:-0}"
THREADS_LIST="${THREADS_LIST:-4,8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
REGMAXES="${REGMAXES:-12,12,12}"
DFL_REGMAX="${DFL_REGMAX:-12}"
PERLEVEL_BOX_OUTPUTS="${PERLEVEL_BOX_OUTPUTS:-300,326,352}"
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --imgsz|--input-size) IMGSZ="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --force-dump) FORCE_DUMP="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --perlevel-box-outputs) PERLEVEL_BOX_OUTPUTS="$2"; shift 2 ;;
    --perlevel-cls-outputs) PERLEVEL_CLS_OUTPUTS="$2"; shift 2 ;;
    --perlevel-strides) PERLEVEL_STRIDES="$2"; shift 2 ;;
    --perlevel-rp-ranges) PERLEVEL_RP_RANGES="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "generate D3 per-level tail contract"
bash "$ROOT/scripts/143_d3_perlevel_tail_contract.sh" \
  --param "$PARAM" \
  --input-size "$IMGSZ" \
  --regmaxes "$REGMAXES" \
  --rp-ranges "$PERLEVEL_RP_RANGES"

if [[ "$FORCE_DUMP" == "1" || ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump input tensors for per-level tail gate"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --frame-stride "$FRAME_STRIDE" \
    --imgsz "$IMGSZ"
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run per-level clean out0 tensor E2E baseline"
"$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --input-size "$IMGSZ" \
  --output-profile out0_baseline \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --json results/json/d3_perlevel_tail_gate_out0_tensor_e2e.json \
  --csv results/raw_csv/d3_perlevel_tail_gate_out0_tensor_e2e.csv \
  --md docs/report/d3_perlevel_tail_gate_out0_tensor_e2e.md

log_cmd "run per-level multi-tail tensor E2E candidate"
"$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$TENSOR_BIN" \
  --meta-json "$TENSOR_JSON" \
  --input-size "$IMGSZ" \
  --output-profile perlevel_tail_fast \
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS" \
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
  --perlevel-strides "$PERLEVEL_STRIDES" \
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
  --dfl-layout coord_bin \
  --dfl-regmax "$DFL_REGMAX" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --json results/json/d3_perlevel_tail_gate_multitail_tensor_e2e.json \
  --csv results/raw_csv/d3_perlevel_tail_gate_multitail_tensor_e2e.csv \
  --md docs/report/d3_perlevel_tail_gate_multitail_tensor_e2e.md

echo "D3 per-level out0 tensor gate: docs/report/d3_perlevel_tail_gate_out0_tensor_e2e.md"
echo "D3 per-level multi-tail tensor gate: docs/report/d3_perlevel_tail_gate_multitail_tensor_e2e.md"

log_cmd "run per-level clean out0 full-video E2E baseline"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$SOURCE_VIDEO" \
  --output-video videos/output/d3_perlevel_tail_gate_out0_video_e2e_100f.mp4 \
  --input-size "$IMGSZ" \
  --output-profile out0_baseline \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --preprocess-variant current_scalar \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw 1 \
  --json results/json/d3_perlevel_tail_gate_out0_video_e2e_100f.json \
  --csv results/raw_csv/d3_perlevel_tail_gate_out0_video_e2e_100f.csv \
  --md docs/report/d3_perlevel_tail_gate_out0_video_e2e_100f.md

log_cmd "run per-level multi-tail full-video E2E candidate"
"$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e" \
  --param "$PARAM" \
  --bin "$BIN" \
  --video "$SOURCE_VIDEO" \
  --output-video videos/output/d3_perlevel_tail_gate_multitail_video_e2e_100f.mp4 \
  --input-size "$IMGSZ" \
  --output-profile perlevel_tail_fast \
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS" \
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
  --perlevel-strides "$PERLEVEL_STRIDES" \
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
  --dfl-layout coord_bin \
  --dfl-regmax "$DFL_REGMAX" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --preprocess-variant current_scalar \
  --warmup "$WARMUP" \
  --max-frames "$MAX_FRAMES" \
  --conf "$CONF" \
  --iou "$IOU" \
  --max-keep "$MAX_KEEP" \
  --draw 1 \
  --json results/json/d3_perlevel_tail_gate_multitail_video_e2e_100f.json \
  --csv results/raw_csv/d3_perlevel_tail_gate_multitail_video_e2e_100f.csv \
  --md docs/report/d3_perlevel_tail_gate_multitail_video_e2e_100f.md

echo "D3 per-level out0 video gate: docs/report/d3_perlevel_tail_gate_out0_video_e2e_100f.md"
echo "D3 per-level multi-tail video gate: docs/report/d3_perlevel_tail_gate_multitail_video_e2e_100f.md"

