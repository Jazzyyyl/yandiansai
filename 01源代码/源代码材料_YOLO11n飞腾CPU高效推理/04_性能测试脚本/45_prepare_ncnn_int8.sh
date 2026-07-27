#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
NCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}"
NCNN2TABLE="${NCNN2TABLE:-$NCNN_BUILD_DIR/tools/quantize/ncnn2table}"
NCNN2INT8="${NCNN2INT8:-$NCNN_BUILD_DIR/tools/quantize/ncnn2int8}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
IMAGE_LIST="${IMAGE_LIST:-datasets/coco2017/subsets/val2017_500.txt}"
OUT_DIR="${OUT_DIR:-models/ncnn/yolo11n_int8_ncnn_kl}"
TABLE="${TABLE:-$OUT_DIR/calibration.table}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
METHOD="${METHOD:-kl}"
PIXEL="${PIXEL:-RGB}"
MEAN="${MEAN:-[0,0,0]}"
NORM="${NORM:-[0.003921568627,0.003921568627,0.003921568627]}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --image-list) IMAGE_LIST="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --table) TABLE="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --pixel) PIXEL="$2"; shift 2 ;;
    --mean) MEAN="$2"; shift 2 ;;
    --norm) NORM="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"

if [[ ! -x "$NCNN2TABLE" || ! -x "$NCNN2INT8" ]]; then
  log_cmd "build NCNN INT8 quantization tools"
  cmake --build "$NCNN_BUILD_DIR" --target ncnn2table ncnn2int8 --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
fi

log_cmd "generate NCNN calibration table"
"$NCNN2TABLE" "$PARAM" "$BIN" "$IMAGE_LIST" "$TABLE" \
  mean="$MEAN" \
  norm="$NORM" \
  shape="[$IMGSZ,$IMGSZ,3]" \
  pixel="$PIXEL" \
  thread="$THREADS" \
  method="$METHOD"

log_cmd "convert NCNN FP32 model to INT8"
"$NCNN2INT8" "$PARAM" "$BIN" "$OUT_DIR/model.ncnn.param" "$OUT_DIR/model.ncnn.bin" "$TABLE"

"$PYTHON_BIN" - "$OUT_DIR" "$PARAM" "$BIN" "$IMAGE_LIST" "$TABLE" "$METHOD" "$IMGSZ" "$PIXEL" "$MEAN" "$NORM" <<'PY'
import json
import sys
import time
from pathlib import Path

out_dir, param, bin_path, image_list, table, method, imgsz, pixel, mean, norm = sys.argv[1:]
report = {
    "timestamp": time.strftime("%F %T"),
    "out_dir": out_dir,
    "out_param": str(Path(out_dir) / "model.ncnn.param"),
    "out_bin": str(Path(out_dir) / "model.ncnn.bin"),
    "src_param": param,
    "src_bin": bin_path,
    "image_list": image_list,
    "table": table,
    "method": method,
    "imgsz": int(imgsz),
    "pixel": pixel,
    "mean": mean,
    "norm": norm,
}
Path("results/json").mkdir(parents=True, exist_ok=True)
Path("results/json/ncnn_int8_prepare.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("int8 report: results/json/ncnn_int8_prepare.json")
PY

echo "int8 model: $OUT_DIR"

