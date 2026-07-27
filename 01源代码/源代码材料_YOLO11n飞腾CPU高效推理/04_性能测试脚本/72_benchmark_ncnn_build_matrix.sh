#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

MATRIX_CSV="${MATRIX_CSV:-results/raw_csv/ncnn_phytium_build_matrix.csv}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-1}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_phytium_build_benchmark.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_phytium_build_benchmark.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_phytium_build_benchmark.md}"

if [[ ! -f "$MATRIX_CSV" ]]; then
  echo "missing build matrix csv: $MATRIX_CSV" >&2
  echo "run scripts/70_build_ncnn_phytium_matrix.sh first" >&2
  exit 2
fi

"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_build_matrix_benchmark.py" \
  --matrix-csv "$MATRIX_CSV" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$INPUT_BIN" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "build benchmark json: $OUT_JSON"
echo "build benchmark csv: $OUT_CSV"
echo "build benchmark md: $OUT_MD"

