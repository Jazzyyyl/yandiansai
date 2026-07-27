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
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-2}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
RUN_VIDEO="${RUN_VIDEO:-1}"
RUN_CONSISTENCY="${RUN_CONSISTENCY:-1}"
RUN_COCO="${RUN_COCO:-1}"
COCO_DATA="${COCO_DATA:-datasets/coco2017/coco_val2017_500.yaml}"
COCO_LIMIT="${COCO_LIMIT:-500}"
COCO_IOU="${COCO_IOU:-0.70}"
PREFIX="${PREFIX:-aorlib_tail_conf${CONF//./p}}"

PERLEVEL_BOX_OUTPUTS="${PERLEVEL_BOX_OUTPUTS:-300,326,352}"
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"
DFL_REGMAX="${DFL_REGMAX:-12}"

if [[ -f "env/aor_math.env" ]]; then
  # shellcheck disable=SC1091
  source "env/aor_math.env"
fi

mkdir -p results/json results/raw_csv docs/report results/ablation videos/output

if [[ ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump video tensors for aorlib tail gate"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --imgsz "$IMGSZ"
fi

log_cmd "build native runners with official AOR mathlib"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

common_tensor=(
  --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e"
  --param "$PARAM"
  --bin "$BIN"
  --input-bin "$TENSOR_BIN"
  --meta-json "$TENSOR_JSON"
  --input-size "$IMGSZ"
  --output-profile perlevel_tail_fast
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS"
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS"
  --perlevel-strides "$PERLEVEL_STRIDES"
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES"
  --dfl-layout coord_bin
  --dfl-regmax "$DFL_REGMAX"
  --threads-list "$THREADS"
  --packing-list "$PACKING"
  --runs "$RUNS"
  --warmup "$WARMUP"
  --conf "$CONF"
  --iou "$IOU"
  --max-keep "$MAX_KEEP"
)

common_video=(
  --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e"
  --param "$PARAM"
  --bin "$BIN"
  --video "$SOURCE_VIDEO"
  --input-size "$IMGSZ"
  --output-profile perlevel_tail_fast
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS"
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS"
  --perlevel-strides "$PERLEVEL_STRIDES"
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES"
  --dfl-layout coord_bin
  --dfl-regmax "$DFL_REGMAX"
  --threads-list "$THREADS"
  --packing-list "$PACKING"
  --preprocess-variant current_scalar
  --warmup "$WARMUP"
  --max-frames "$MAX_FRAMES"
  --conf "$CONF"
  --iou "$IOU"
  --max-keep "$MAX_KEEP"
  --draw 0
)

run_tensor_backend() {
  local name="$1"
  local backend="$2"
  log_cmd "tensor E2E backend=$backend"
  env PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
    PHYTIUM_DFL_EXP_BACKEND="$backend" \
    PHYTIUM_SCORE_SIGMOID_BACKEND=exact \
    "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    "${common_tensor[@]}" \
    --json "results/json/${PREFIX}_${name}_tensor_e2e.json" \
    --csv "results/raw_csv/${PREFIX}_${name}_tensor_e2e.csv" \
    --md "docs/report/${PREFIX}_${name}_tensor_e2e.md"
}

run_video_backend() {
  local name="$1"
  local backend="$2"
  [[ "$RUN_VIDEO" == "1" ]] || return 0
  log_cmd "video E2E backend=$backend"
  env PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
    PHYTIUM_DFL_EXP_BACKEND="$backend" \
    PHYTIUM_SCORE_SIGMOID_BACKEND=exact \
    "$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
    "${common_video[@]}" \
    --output-video "videos/output/${PREFIX}_${name}_video_e2e_100f.mp4" \
    --json "results/json/${PREFIX}_${name}_video_e2e_100f.json" \
    --csv "results/raw_csv/${PREFIX}_${name}_video_e2e_100f.csv" \
    --md "docs/report/${PREFIX}_${name}_video_e2e_100f.md"
}

for pair in "exact:exact" "aor:aor" "aorlib:aorlib"; do
  name="${pair%%:*}"
  backend="${pair#*:}"
  run_tensor_backend "$name" "$backend"
  run_video_backend "$name" "$backend"
done

if [[ "$RUN_CONSISTENCY" == "1" ]]; then
  for pair in "exact:exact" "aorlib:aorlib"; do
    name="${pair%%:*}"
    backend="${pair#*:}"
    log_cmd "tail consistency backend=$backend"
    env PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
      PHYTIUM_DFL_EXP_BACKEND="$backend" \
      PHYTIUM_SCORE_SIGMOID_BACKEND=exact \
      PRED_JSON="results/json/${PREFIX}_${name}_tail_consistency_predict.json" \
      OUT_JSON="results/json/${PREFIX}_${name}_tail_consistency.json" \
      OUT_CSV="results/raw_csv/${PREFIX}_${name}_tail_consistency.csv" \
      OUT_MD="docs/report/${PREFIX}_${name}_tail_consistency.md" \
      CONF="$CONF" \
      bash "$ROOT/scripts/145_d3_perlevel_tail_consistency.sh"
  done
fi

coco_args=()
if [[ "$RUN_COCO" == "1" ]]; then
  for pair in "exact:exact" "aorlib:aorlib"; do
    name="${pair%%:*}"
    backend="${pair#*:}"
    tag="${PREFIX}_coco${COCO_LIMIT}_${name}"
    coco_tensor_bin="results/ablation/${tag}_tensors.bin"
    coco_tensor_json="results/json/${tag}_tensors.json"
    coco_pred_json="results/json/${tag}_tail_predict.json"
    log_cmd "dump COCO tensors backend=$backend"
    "$PYTHON_BIN" "$ROOT/src/analysis/dump_coco_ncnn_tensors.py" \
      --data "$COCO_DATA" \
      --limit "$COCO_LIMIT" \
      --imgsz "$IMGSZ" \
      --out-bin "$coco_tensor_bin" \
      --json "$coco_tensor_json"
    log_cmd "COCO tail predict backend=$backend"
    env PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
      PHYTIUM_DFL_EXP_BACKEND="$backend" \
      PHYTIUM_SCORE_SIGMOID_BACKEND=exact \
      "$ROOT/build/ncnn_runner/ncnn_tail_decode_predict" \
      --param "$PARAM" \
      --bin "$BIN" \
      --input-bin "$coco_tensor_bin" \
      --meta-json "$coco_tensor_json" \
      --input-size "$IMGSZ" \
      --threads "$THREADS" \
      --packing "$PACKING" \
      --warmup "$WARMUP" \
      --conf "$CONF" \
      --iou "$COCO_IOU" \
      --max-keep "$MAX_KEEP" \
      --fast-profile perlevel_tail_fast \
      --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS" \
      --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS" \
      --perlevel-strides "$PERLEVEL_STRIDES" \
      --perlevel-rp-ranges "$PERLEVEL_RP_RANGES" \
      --dfl-layout coord_bin \
      --dfl-regmax "$DFL_REGMAX" \
      --json "$coco_pred_json"
    log_cmd "COCO eval backend=$backend"
    "$PYTHON_BIN" "$ROOT/src/analysis/r4_tail_decode_coco_eval.py" \
      --pred-json "$coco_pred_json" \
      --tensor-json "$coco_tensor_json" \
      --data "$COCO_DATA" \
      --baseline-coco-json "results/json/${tag}_baseline_coco_predictions.json" \
      --fast-coco-json "results/json/${tag}_fast_coco_predictions.json" \
      --json "results/json/${tag}_coco_eval.json" \
      --csv "results/raw_csv/${PREFIX}_coco_eval.csv" \
      --md "docs/report/${tag}_coco_eval.md"
    coco_args+=(--coco "${name}=results/json/${tag}_coco_eval.json")
  done
fi

report_args=(
  --tensor "exact=results/json/${PREFIX}_exact_tensor_e2e.json"
  --tensor "aor=results/json/${PREFIX}_aor_tensor_e2e.json"
  --tensor "aorlib=results/json/${PREFIX}_aorlib_tensor_e2e.json"
  --json "results/json/${PREFIX}_gate.json"
  --csv "results/raw_csv/${PREFIX}_gate.csv"
  --md "docs/report/${PREFIX}_gate.md"
)
if [[ "$RUN_VIDEO" == "1" ]]; then
  report_args+=(
    --video "exact=results/json/${PREFIX}_exact_video_e2e_100f.json"
    --video "aor=results/json/${PREFIX}_aor_video_e2e_100f.json"
    --video "aorlib=results/json/${PREFIX}_aorlib_video_e2e_100f.json"
  )
fi
if [[ "$RUN_CONSISTENCY" == "1" ]]; then
  report_args+=(
    --consistency-exact "results/json/${PREFIX}_exact_tail_consistency.json"
    --consistency-aorlib "results/json/${PREFIX}_aorlib_tail_consistency.json"
  )
fi
report_args+=("${coco_args[@]}")

log_cmd "summarize official AORLIB tail gate"
"$PYTHON_BIN" "$ROOT/src/analysis/aorlib_tail_gate_report.py" "${report_args[@]}"

echo "Official AORLIB tail gate: docs/report/${PREFIX}_gate.md"

