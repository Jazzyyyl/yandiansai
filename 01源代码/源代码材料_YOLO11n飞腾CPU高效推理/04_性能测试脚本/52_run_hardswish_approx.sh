#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SRC_PARAM="${SRC_PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
SRC_BIN="${SRC_BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
GRAPH_JSON="${GRAPH_JSON:-results/json/graph_innovation_yolo11n.json}"
TOPK_LIST="${TOPK_LIST:-4,12,all}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/hardswish_approx}"
IMGSZ="${IMGSZ:-640}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
SPEED_GATE="${SPEED_GATE:-1.05}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-param) SRC_PARAM="$2"; shift 2 ;;
    --src-bin) SRC_BIN="$2"; shift 2 ;;
    --graph-json) GRAPH_JSON="$2"; shift 2 ;;
    --topk-list) TOPK_LIST="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --speed-gate) SPEED_GATE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$GRAPH_JSON" ]]; then
  "$PYTHON_BIN" "$ROOT/src/analysis/graph_innovation_explorer.py" \
    --param "$SRC_PARAM" \
    --json "$GRAPH_JSON" \
    --md "docs/report/graph_innovation_exploration.md"
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "baseline native tensor E2E for HardSwish experiment"
bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh" \
  --param "$SRC_PARAM" \
  --bin "$SRC_BIN" \
  --imgsz "$IMGSZ" \
  --tensor-bin "$TENSOR_BIN" \
  --tensor-json "$TENSOR_JSON" \
  --tensor-limit "$TENSOR_LIMIT" \
  --threads-list "$THREADS_LIST" \
  --packing-list "$PACKING_LIST" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --json "results/json/hardswish_approx_baseline_native_e2e_100f.json" \
  --csv "results/raw_csv/hardswish_approx_baseline_native_e2e_100f.csv" \
  --md "docs/report/hardswish_approx_baseline_native_e2e_100f.md"

variant_args=()
IFS=',' read -r -a topks <<< "$TOPK_LIST"
for topk in "${topks[@]}"; do
  topk="$(echo "$topk" | xargs)"
  [[ -z "$topk" ]] && continue
  name="top${topk}"
  if [[ "$topk" == "all" ]]; then
    name="all"
  fi
  out_dir="$OUT_ROOT/yolo11n_hardswish_${name}_ncnn_model"
  rewrite_json="results/json/rewrite_ncnn_conv_hardswish_${name}.json"
  e2e_json="results/json/hardswish_${name}_native_e2e_100f.json"
  log_cmd "rewrite HardSwish approximation $name"
  "$PYTHON_BIN" "$ROOT/src/analysis/rewrite_ncnn_conv_hardswish.py" \
    --src-param "$SRC_PARAM" \
    --src-bin "$SRC_BIN" \
    --graph-json "$GRAPH_JSON" \
    --topk "$topk" \
    --out-dir "$out_dir" \
    --json "$rewrite_json"

  log_cmd "native tensor E2E HardSwish approximation $name"
  bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh" \
    --param "$out_dir/model.ncnn.param" \
    --bin "$out_dir/model.ncnn.bin" \
    --imgsz "$IMGSZ" \
    --tensor-bin "$TENSOR_BIN" \
    --tensor-json "$TENSOR_JSON" \
    --tensor-limit "$TENSOR_LIMIT" \
    --threads-list "$THREADS_LIST" \
    --packing-list "$PACKING_LIST" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --json "$e2e_json" \
    --csv "results/raw_csv/hardswish_${name}_native_e2e_100f.csv" \
    --md "docs/report/hardswish_${name}_native_e2e_100f.md"
  variant_args+=(--variant "${name}:${rewrite_json}:${e2e_json}")
done

"$PYTHON_BIN" "$ROOT/src/analysis/hardswish_approx_report.py" \
  --baseline-json "results/json/hardswish_approx_baseline_native_e2e_100f.json" \
  --speed-gate "$SPEED_GATE" \
  --json "results/json/hardswish_approx_summary.json" \
  --md "docs/report/hardswish_approx_operator.md" \
  "${variant_args[@]}"

echo "HardSwish approximation report: docs/report/hardswish_approx_operator.md"

