#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

DATA="${DATA:-$ROOT/datasets/coco2017/coco_val2017_500.yaml}"
TAG="${TAG:-$(basename "$DATA" .yaml)}"
CSV="${CSV:-$ROOT/results/raw_csv/val_coco2017_matrix.csv}"
PROJECT="${PROJECT:-}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-1}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
RUN_GATE="${RUN_GATE:-1}"
CANDIDATES_ONLY="${CANDIDATES_ONLY:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --csv) CSV="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --candidates) CANDIDATES_ONLY="$2"; shift 2 ;;
    --no-gate) RUN_GATE=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$PROJECT" ]; then
  PROJECT="$ROOT/results/val_runs/public_$TAG"
fi

if [ ! -f "$DATA" ]; then
  echo "data yaml not found: $DATA" >&2
  exit 2
fi

mkdir -p "$ROOT/results/json" "$ROOT/results/raw_csv" "$ROOT/results/logs" "$PROJECT"

CANDIDATES=(
  "yolo11n_pt|$ROOT/models/raw/yolo11n.pt"
  "yolo11n_ort_fp32|$ROOT/models/onnx/yolo11n_640.onnx"
  "yolo11n_ncnn_fp32|$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model"
  "yolo11n_ort_int8_qdq|$ROOT/models/onnx/yolo11n_640_static_qdq_conv_u8s8.onnx"
  "legacy_small_model_ort_fp32|$ROOT/models/onnx/legacy_small_model_640.onnx"
  "legacy_small_model_ncnn_fp32|$ROOT/models/ncnn/legacy_small_model_ultralytics_ncnn_model"
)

for entry in "${CANDIDATES[@]}"; do
  name="${entry%%|*}"
  model="${entry#*|}"
  if [ -n "$CANDIDATES_ONLY" ]; then
    case ",$CANDIDATES_ONLY," in
      *,"$name",*) ;;
      *) log_cmd "skip filtered candidate: $name"; continue ;;
    esac
  fi
  if [ ! -e "$model" ]; then
    log_cmd "skip missing candidate: $name -> $model"
    continue
  fi
  json="$ROOT/results/json/val_${TAG}_${name}.json"
  log="$ROOT/results/logs/val_${TAG}_${name}.log"
  log_cmd "validate $name on $DATA"
  if ! bash "$ROOT/scripts/07_validate_map.sh" \
      --model "$model" \
      --data "$DATA" \
      --imgsz "$IMGSZ" \
      --batch "$BATCH" \
      --device "$DEVICE" \
      --workers "$WORKERS" \
      --project "$PROJECT" \
      --name "$name" \
      --json "$json" \
      --csv "$CSV" 2>&1 | tee "$log"; then
    log_cmd "validation failed: $name; see $log"
  fi
done

if [ "$RUN_GATE" = "1" ]; then
  bash "$ROOT/scripts/25_accuracy_gate.sh" \
    --json-glob "$ROOT/results/json/val_${TAG}_*.json" \
    --tag "$TAG" \
    --json "$ROOT/results/json/accuracy_gate_${TAG}.json" \
    --md "$ROOT/docs/report/public_dataset_accuracy.md"
fi

