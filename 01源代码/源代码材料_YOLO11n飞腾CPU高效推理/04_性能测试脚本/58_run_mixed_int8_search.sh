#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
NCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}"
NCNN2INT8="${NCNN2INT8:-$NCNN_BUILD_DIR/tools/quantize/ncnn2int8}"
SRC_DIR="${SRC_DIR:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
SRC_PARAM="${SRC_PARAM:-$SRC_DIR/model.ncnn.param}"
SRC_BIN="${SRC_BIN:-$SRC_DIR/model.ncnn.bin}"
CALIB_DIR="${CALIB_DIR:-models/ncnn/yolo11n_int8_ncnn_kl_calib500}"
CALIB_TABLE="${CALIB_TABLE:-$CALIB_DIR/calibration.table}"
IMAGE_LIST="${IMAGE_LIST:-datasets/coco2017/subsets/val2017_500.txt}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/mixed_int8}"
MIXED_VARIANTS="${MIXED_VARIANTS:-conv9:conv_9;conv8_conv13:conv_8,conv_13;conv9_conv4:conv_9,conv_4;viable4:conv_9,conv_4,conv_8,conv_13}"
IMGSZ="${IMGSZ:-640}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors.json}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
SPEED_GATE="${SPEED_GATE:-1.05}"
CANDIDATE_RETENTION_GATE="${CANDIDATE_RETENTION_GATE:-0.90}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ncnn-root) NCNN_ROOT="$2"; shift 2 ;;
    --ncnn-build-dir) NCNN_BUILD_DIR="$2"; NCNN2INT8="$NCNN_BUILD_DIR/tools/quantize/ncnn2int8"; shift 2 ;;
    --ncnn2int8) NCNN2INT8="$2"; shift 2 ;;
    --src-dir) SRC_DIR="$2"; SRC_PARAM="$2/model.ncnn.param"; SRC_BIN="$2/model.ncnn.bin"; shift 2 ;;
    --src-param) SRC_PARAM="$2"; shift 2 ;;
    --src-bin) SRC_BIN="$2"; shift 2 ;;
    --calib-dir) CALIB_DIR="$2"; CALIB_TABLE="$2/calibration.table"; shift 2 ;;
    --calib-table) CALIB_TABLE="$2"; shift 2 ;;
    --image-list) IMAGE_LIST="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --variants) MIXED_VARIANTS="$2"; shift 2 ;;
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

if [[ ! -x "$NCNN2INT8" ]]; then
  log_cmd "build NCNN INT8 conversion tool"
  cmake --build "$NCNN_BUILD_DIR" --target ncnn2int8 --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
fi

if [[ ! -f "$CALIB_TABLE" ]]; then
  log_cmd "calibration table missing; build calib500 full INT8 assets for table reuse"
  bash "$ROOT/scripts/45_prepare_ncnn_int8.sh" \
    --param "$SRC_PARAM" \
    --bin "$SRC_BIN" \
    --image-list "$IMAGE_LIST" \
    --out-dir "$CALIB_DIR" \
    --table "$CALIB_TABLE" \
    --imgsz "$IMGSZ"
fi

log_cmd "generate protected mixed-INT8 NCNN variants"
"$PYTHON_BIN" "$ROOT/src/analysis/prepare_ncnn_mixed_int8.py" \
  --src-param "$SRC_PARAM" \
  --src-bin "$SRC_BIN" \
  --src-dir "$SRC_DIR" \
  --calibration-table "$CALIB_TABLE" \
  --ncnn2int8 "$NCNN2INT8" \
  --out-root "$OUT_ROOT" \
  --variants "$MIXED_VARIANTS" \
  --json "results/json/ncnn_mixed_int8_prepare.json"

log_cmd "baseline native tensor E2E for mixed-INT8 screen"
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
  --json "results/json/mixed_int8_baseline_native_e2e_100f.json" \
  --csv "results/raw_csv/mixed_int8_baseline_native_e2e_100f.csv" \
  --md "docs/report/mixed_int8_baseline_native_e2e_100f.md"

variant_args=()
IFS=';' read -r -a variants <<< "$MIXED_VARIANTS"
for item in "${variants[@]}"; do
  item="$(echo "$item" | xargs)"
  [[ -z "$item" ]] && continue
  name="${item%%:*}"
  model_dir="$OUT_ROOT/yolo11n_mixed_int8_${name}_ncnn_model"
  e2e_json="results/json/mixed_int8_${name}_native_e2e_100f.json"
  log_cmd "native tensor E2E mixed-INT8 $name"
  bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh" \
    --param "$model_dir/model.ncnn.param" \
    --bin "$model_dir/model.ncnn.bin" \
    --imgsz "$IMGSZ" \
    --tensor-bin "$TENSOR_BIN" \
    --tensor-json "$TENSOR_JSON" \
    --tensor-limit "$TENSOR_LIMIT" \
    --threads-list "$THREADS_LIST" \
    --packing-list "$PACKING_LIST" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --json "$e2e_json" \
    --csv "results/raw_csv/mixed_int8_${name}_native_e2e_100f.csv" \
    --md "docs/report/mixed_int8_${name}_native_e2e_100f.md"
  variant_args+=(--variant "${name}:${e2e_json}")
done

"$PYTHON_BIN" "$ROOT/src/analysis/mixed_int8_report.py" \
  --prepare-json "results/json/ncnn_mixed_int8_prepare.json" \
  --baseline-json "results/json/mixed_int8_baseline_native_e2e_100f.json" \
  --speed-gate "$SPEED_GATE" \
  --candidate-retention-gate "$CANDIDATE_RETENTION_GATE" \
  --json "results/json/ncnn_mixed_int8_summary.json" \
  --md "docs/report/ncnn_mixed_precision_search.md" \
  "${variant_args[@]}"

echo "mixed INT8 report: docs/report/ncnn_mixed_precision_search.md"

