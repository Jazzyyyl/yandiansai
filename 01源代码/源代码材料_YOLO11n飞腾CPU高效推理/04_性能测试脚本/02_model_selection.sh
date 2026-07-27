#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SOURCE="${SOURCE:-$ROOT/datasets/calib/contest_desc.jpg}"
RUNS="${RUNS:-6}"
THREADS="${THREADS:-8}"
IMGSZ="${IMGSZ:-640}"
EXPORT_EXTRA_ARGS="${EXPORT_EXTRA_ARGS:---no-simplify}"

MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]; then
  MODELS=(
    "$ROOT/models/raw/yolo26n.pt"
    "$ROOT/models/raw/yolo11n.pt"
    "$ROOT/models/raw/legacy_small_model.pt"
  )
fi

for model in "${MODELS[@]}"; do
  if [ ! -f "$model" ]; then
    echo "Skip missing model: $model" >&2
    continue
  fi
  name="$(basename "$model" .pt)"
  bash "$ROOT/scripts/03_benchmark_pytorch.sh" \
    --model "$model" \
    --source "$SOURCE" \
    --runs "$RUNS" \
    --threads "$THREADS" \
    --imgsz "$IMGSZ" \
    --csv "$ROOT/results/raw_csv/model_select_${name}_pytorch.csv" \
    --json "$ROOT/results/json/model_select_${name}_pytorch.json"
  bash "$ROOT/scripts/04_export_onnx.sh" \
    --model "$model" \
    --imgsz "$IMGSZ" \
    --output "$ROOT/models/onnx/${name}_${IMGSZ}.onnx" \
    $EXPORT_EXTRA_ARGS
done

