#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_real_input_tensors.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_real_input_tensors.json}"

"$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
  --out-bin "$TENSOR_BIN" \
  --json "$TENSOR_JSON" \
  --limit "${TENSOR_LIMIT:-20}" \
  --imgsz "${IMGSZ:-640}"

bash "$ROOT/scripts/32_benchmark_ncnn_runtime_options.sh" \
  --input-bin "$TENSOR_BIN" \
  --json "${RUNTIME_JSON:-results/json/ncnn_runtime_options_yolo11n_real_tensors.json}" \
  --csv "${RUNTIME_CSV:-results/raw_csv/ncnn_runtime_options_yolo11n_real_tensors.csv}" \
  --md "${RUNTIME_MD:-docs/report/ncnn_runtime_options_real_tensors.md}" \
  --threads-list "${RUNTIME_THREADS_LIST:-1,2,4,6,8}" \
  --packing-list "${RUNTIME_PACKING_LIST:-0,1}" \
  --runs "${RUNTIME_RUNS:-5}" \
  --warmup "${RUNTIME_WARMUP:-2}"

echo "tensor json: $TENSOR_JSON"

