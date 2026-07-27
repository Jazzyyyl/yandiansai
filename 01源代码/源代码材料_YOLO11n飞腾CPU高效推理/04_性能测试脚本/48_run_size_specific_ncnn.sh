#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

WEIGHTS="${WEIGHTS:-models/raw/yolo11n.pt}"
DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
SIZES="${SIZES:-576,512}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
VAL_CSV="${VAL_CSV:-results/raw_csv/size_specific_ncnn_val.csv}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/size_specific}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"
FORCE_DUMP="${FORCE_DUMP:-0}"
DO_VALIDATE="${DO_VALIDATE:-1}"
DO_E2E="${DO_E2E:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --sizes) SIZES="$2"; shift 2 ;;
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --frame-stride) FRAME_STRIDE="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --val-csv) VAL_CSV="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --force-export) FORCE_EXPORT=1; shift ;;
    --force-dump) FORCE_DUMP=1; shift ;;
    --skip-validate) DO_VALIDATE=0; shift ;;
    --skip-e2e) DO_E2E=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$WEIGHTS" ]]; then
  echo "weights not found: $WEIGHTS" >&2
  exit 2
fi

IFS=',' read -r -a size_list <<< "$SIZES"
for size in "${size_list[@]}"; do
  size="$(echo "$size" | xargs)"
  [[ -z "$size" ]] && continue
  model_dir="$OUT_ROOT/yolo11n_${size}_ultralytics_ncnn_model"
  log_cmd "export YOLO11n NCNN size=$size -> $model_dir"
  export_args=(--model "$WEIGHTS" --output-dir "$model_dir" --imgsz "$size" --device cpu)
  if [[ "$FORCE_EXPORT" == "1" || ! -f "$model_dir/model.ncnn.param" || ! -f "$model_dir/model.ncnn.bin" ]]; then
    export_args+=(--force-export)
  fi
  "$PYTHON_BIN" "$ROOT/src/export_ncnn/export_ultralytics_ncnn.py" "${export_args[@]}"

  if [[ "$DO_VALIDATE" == "1" ]]; then
    tag="coco_val2017_500_yolo11n_ncnn_img${size}_specific"
    log_cmd "validate size-specific NCNN size=$size"
    if ! bash "$ROOT/scripts/07_validate_map.sh" \
        --model "$model_dir" \
        --data "$DATA" \
        --imgsz "$size" \
        --batch 1 \
        --device cpu \
        --workers 0 \
        --project "$ROOT/results/val_runs/size_specific_$size" \
        --name "yolo11n_ncnn_img${size}_specific" \
        --json "results/json/val_${tag}.json" \
        --csv "$VAL_CSV" 2>&1 | tee "results/logs/val_${tag}.log"; then
      log_cmd "validation failed for size=$size; continuing"
    fi
  fi

  if [[ "$DO_E2E" == "1" ]]; then
    tensor_bin="results/ablation/ncnn_video_input_tensors_img${size}.bin"
    tensor_json="results/json/ncnn_video_input_tensors_img${size}.json"
    if [[ "$FORCE_DUMP" == "1" || ! -f "$tensor_bin" || ! -f "$tensor_json" ]]; then
      log_cmd "dump video tensors size=$size"
      "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
        --source-video "$SOURCE_VIDEO" \
        --out-bin "$tensor_bin" \
        --json "$tensor_json" \
        --limit "$TENSOR_LIMIT" \
        --frame-stride "$FRAME_STRIDE" \
        --imgsz "$size"
    fi
    log_cmd "native tensor E2E size=$size"
    "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
      --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
      --param "$model_dir/model.ncnn.param" \
      --bin "$model_dir/model.ncnn.bin" \
      --input-bin "$tensor_bin" \
      --meta-json "$tensor_json" \
      --input-size "$size" \
      --threads-list "$THREADS_LIST" \
      --packing-list "$PACKING_LIST" \
      --runs "$RUNS" \
      --warmup "$WARMUP" \
      --json "results/json/size_specific_yolo11n_ncnn_img${size}_native_e2e_100f.json" \
      --csv "results/raw_csv/size_specific_yolo11n_ncnn_img${size}_native_e2e_100f.csv" \
      --md "docs/report/size_specific_yolo11n_ncnn_img${size}_native_e2e_100f.md"
  fi
done

"$PYTHON_BIN" "$ROOT/src/analysis/size_specific_ncnn_report.py" \
  --sizes "$SIZES" \
  --json "results/json/size_specific_ncnn_export_summary.json" \
  --md "docs/report/size_specific_ncnn_export.md"

echo "size-specific report: docs/report/size_specific_ncnn_export.md"

