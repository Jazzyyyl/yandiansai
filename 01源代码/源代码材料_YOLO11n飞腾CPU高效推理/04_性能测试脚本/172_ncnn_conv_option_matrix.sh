#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BENCH="${BENCH:-build/ncnn_runner/ncnn_infer_bench}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
RUNS="${RUNS:-3}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_conv_option_matrix.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_conv_option_matrix.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_conv_option_matrix.md}"
INCLUDE_PRECISION_STORAGE="${INCLUDE_PRECISION_STORAGE:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) BENCH="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --input-bin) INPUT_BIN="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --include-precision-storage) INCLUDE_PRECISION_STORAGE=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_CSV")" "$(dirname "$OUT_MD")"

if [[ ! -x "$BENCH" ]]; then
  log_cmd "build native NCNN runner"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

extra_args=()
if [[ "$INCLUDE_PRECISION_STORAGE" == "1" ]]; then
  extra_args+=(--include-precision-storage)
fi

log_cmd "run NCNN convolution option matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_conv_option_matrix.py" \
  --bench "$BENCH" \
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
  --md "$OUT_MD" \
  "${extra_args[@]}"

echo "conv option matrix json: $OUT_JSON"
echo "conv option matrix csv: $OUT_CSV"
echo "conv option matrix md: $OUT_MD"

