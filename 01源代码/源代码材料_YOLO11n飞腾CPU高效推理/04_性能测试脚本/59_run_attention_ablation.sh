#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SRC_DIR="${SRC_DIR:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
SRC_PARAM="${SRC_PARAM:-$SRC_DIR/model.ncnn.param}"
SRC_BIN="${SRC_BIN:-$SRC_DIR/model.ncnn.bin}"
OUTPUT="${OUTPUT:-out0}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/attention_ablation}"
VARIANTS="${VARIANTS:-local_only,residual_only}"
IMGSZ="${IMGSZ:-640}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
SPEED_GATE="${SPEED_GATE:-1.03}"
CANDIDATE_RETENTION_GATE="${CANDIDATE_RETENTION_GATE:-0.50}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-dir) SRC_DIR="$2"; SRC_PARAM="$2/model.ncnn.param"; SRC_BIN="$2/model.ncnn.bin"; shift 2 ;;
    --src-param) SRC_PARAM="$2"; shift 2 ;;
    --src-bin) SRC_BIN="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --speed-gate) SPEED_GATE="$2"; shift 2 ;;
    --candidate-retention-gate) CANDIDATE_RETENTION_GATE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "baseline native tensor E2E for attention ablation"
bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh" \
  --param "$SRC_PARAM" \
  --bin "$SRC_BIN" \
  --output "$OUTPUT" \
  --imgsz "$IMGSZ" \
  --tensor-bin "$TENSOR_BIN" \
  --tensor-json "$TENSOR_JSON" \
  --tensor-limit "$TENSOR_LIMIT" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --json "results/json/attention_ablation_baseline_native_e2e_100f.json" \
  --csv "results/raw_csv/attention_ablation_baseline_native_e2e_100f.csv" \
  --md "docs/report/attention_ablation_baseline_native_e2e_100f.md"

variant_args=()
IFS=',' read -r -a variant_list <<< "$VARIANTS"
for variant in "${variant_list[@]}"; do
  variant="$(echo "$variant" | xargs)"
  [[ -z "$variant" ]] && continue
  model_dir="$OUT_ROOT/yolo11n_attention_${variant}_ncnn_model"
  rewrite_json="results/json/rewrite_ncnn_attention_${variant}.json"
  e2e_json="results/json/attention_${variant}_native_e2e_100f.json"

  log_cmd "rewrite attention ablation $variant"
  "$PYTHON_BIN" "$ROOT/src/analysis/rewrite_ncnn_attention_ablation.py" \
    --src-param "$SRC_PARAM" \
    --src-bin "$SRC_BIN" \
    --src-dir "$SRC_DIR" \
    --variant "$variant" \
    --out-dir "$model_dir" \
    --json "$rewrite_json"

  log_cmd "native tensor E2E attention ablation $variant"
  bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh" \
    --param "$model_dir/model.ncnn.param" \
    --bin "$model_dir/model.ncnn.bin" \
    --output "$OUTPUT" \
    --imgsz "$IMGSZ" \
    --tensor-bin "$TENSOR_BIN" \
    --tensor-json "$TENSOR_JSON" \
    --tensor-limit "$TENSOR_LIMIT" \
    --threads-list "$THREADS_LIST" \
    --packing-list "$PACKING_LIST" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --json "$e2e_json" \
    --csv "results/raw_csv/attention_${variant}_native_e2e_100f.csv" \
    --md "docs/report/attention_${variant}_native_e2e_100f.md"
  variant_args+=(--variant "${variant}:${rewrite_json}:${e2e_json}")
done

"$PYTHON_BIN" "$ROOT/src/analysis/attention_ablation_report.py" \
  --baseline-json "results/json/attention_ablation_baseline_native_e2e_100f.json" \
  --speed-gate "$SPEED_GATE" \
  --candidate-retention-gate "$CANDIDATE_RETENTION_GATE" \
  --json "results/json/attention_ablation_summary.json" \
  --md "docs/report/attention_ablation_exploration.md" \
  "${variant_args[@]}"

echo "attention ablation report: docs/report/attention_ablation_exploration.md"

