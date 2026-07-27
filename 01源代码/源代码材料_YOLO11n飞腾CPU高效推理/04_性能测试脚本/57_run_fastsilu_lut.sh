#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
NCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}"
SRC_PARAM="${SRC_PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
SRC_BIN="${SRC_BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
GRAPH_JSON="${GRAPH_JSON:-results/json/graph_innovation_yolo11n.json}"
TOPK_LIST="${TOPK_LIST:-4,12,all}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/fastsilu_lut}"
IMGSZ="${IMGSZ:-640}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
SPEED_GATE="${SPEED_GATE:-1.05}"
ACTIVATION_SEARCH_JSON="${ACTIVATION_SEARCH_JSON:-results/json/fastsilu_approx_search.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ncnn-root) NCNN_ROOT="$2"; shift 2 ;;
    --ncnn-build-dir) NCNN_BUILD_DIR="$2"; shift 2 ;;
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
    --activation-search-json) ACTIVATION_SEARCH_JSON="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$GRAPH_JSON" ]]; then
  "$PYTHON_BIN" "$ROOT/src/analysis/graph_innovation_explorer.py" \
    --param "$SRC_PARAM" \
    --json "$GRAPH_JSON" \
    --md "docs/report/graph_innovation_exploration.md"
fi

log_cmd "patch NCNN FastSiLU LUT activation_type=8"
"$PYTHON_BIN" "$ROOT/src/ncnn/patch_ncnn_fastsilu_lut.py" --ncnn-root "$NCNN_ROOT"

log_cmd "rebuild patched NCNN static library"
if ! cmake --build "$NCNN_BUILD_DIR" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"; then
  cmake --build "$NCNN_BUILD_DIR" --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "baseline native tensor E2E for FastSiLU LUT experiment"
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
  --json "results/json/fastsilu_lut_baseline_native_e2e_100f.json" \
  --csv "results/raw_csv/fastsilu_lut_baseline_native_e2e_100f.csv" \
  --md "docs/report/fastsilu_lut_baseline_native_e2e_100f.md"

variant_args=()
IFS=',' read -r -a topks <<< "$TOPK_LIST"
for topk in "${topks[@]}"; do
  topk="$(echo "$topk" | xargs)"
  [[ -z "$topk" ]] && continue
  name="top${topk}"
  if [[ "$topk" == "all" ]]; then
    name="all"
  fi
  out_dir="$OUT_ROOT/yolo11n_fastsilu_${name}_ncnn_model"
  rewrite_json="results/json/rewrite_ncnn_conv_fastsilu_${name}.json"
  e2e_json="results/json/fastsilu_${name}_native_e2e_100f.json"
  log_cmd "rewrite FastSiLU LUT approximation $name"
  "$PYTHON_BIN" "$ROOT/src/analysis/rewrite_ncnn_conv_fastsilu.py" \
    --src-param "$SRC_PARAM" \
    --src-bin "$SRC_BIN" \
    --graph-json "$GRAPH_JSON" \
    --topk "$topk" \
    --out-dir "$out_dir" \
    --json "$rewrite_json"

  log_cmd "native tensor E2E FastSiLU LUT approximation $name"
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
    --csv "results/raw_csv/fastsilu_${name}_native_e2e_100f.csv" \
    --md "docs/report/fastsilu_${name}_native_e2e_100f.md"
  variant_args+=(--variant "${name}:${rewrite_json}:${e2e_json}")
done

"$PYTHON_BIN" "$ROOT/src/analysis/fastsilu_lut_report.py" \
  --baseline-json "results/json/fastsilu_lut_baseline_native_e2e_100f.json" \
  --activation-search-json "$ACTIVATION_SEARCH_JSON" \
  --speed-gate "$SPEED_GATE" \
  --json "results/json/fastsilu_lut_summary.json" \
  --md "docs/report/fastsilu_lut_operator.md" \
  "${variant_args[@]}"

echo "FastSiLU LUT operator report: docs/report/fastsilu_lut_operator.md"

