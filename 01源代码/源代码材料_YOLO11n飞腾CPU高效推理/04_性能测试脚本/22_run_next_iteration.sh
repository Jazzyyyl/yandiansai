#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

REAL_VIDEO="${REAL_VIDEO:-}"
if [ -z "$REAL_VIDEO" ]; then
  REAL_VIDEO="$(find "$ROOT/videos/input/real" -maxdepth 1 -type f \( -name '*.mp4' -o -name '*.avi' -o -name '*.mov' -o -name '*.mkv' \) 2>/dev/null | sort | head -n 1 || true)"
fi

if [ -z "$REAL_VIDEO" ]; then
  if [ ! -f "$ROOT/videos/input/contest_desc_demo.mp4" ]; then
    "$PYTHON_BIN" "$ROOT/src/pipeline/make_demo_video.py" \
      --image "$ROOT/datasets/calib/contest_desc.jpg" \
      --output "$ROOT/videos/input/contest_desc_demo.mp4" \
      --frames 30 --fps 10 --width 1280 --height 720
  fi
  REAL_VIDEO="$ROOT/videos/input/contest_desc_demo.mp4"
  VIDEO_NOTE="proxy_demo"
else
  VIDEO_NOTE="real_video"
fi

log_cmd "using video: $REAL_VIDEO ($VIDEO_NOTE)"

if [ -f "$ROOT/models/raw/yolo11n.pt" ]; then
  bash "$ROOT/scripts/19_prepare_real_val.sh" \
    --output "$ROOT/datasets/real_val" \
    --video "$REAL_VIDEO" \
    --frames "${REAL_VAL_FRAMES:-80}" \
    --stride "${REAL_VAL_STRIDE:-1}" \
    --label-source pseudo \
    --model "$ROOT/models/raw/yolo11n.pt" \
    --imgsz "${IMGSZ:-640}" \
    --overwrite
else
  log_cmd "models/raw/yolo11n.pt missing; skip pseudo validation dataset generation"
fi

if [ -f "$ROOT/datasets/real_val/data.yaml" ]; then
  VAL_CSV="$ROOT/results/raw_csv/val_real_subset.csv"
  for model in \
    "$ROOT/models/raw/yolo11n.pt" \
    "$ROOT/models/onnx/yolo11n_640.onnx" \
    "$ROOT/models/onnx/yolo11n_640_static_qdq_conv_u8s8.onnx" \
    "$ROOT/models/onnx/legacy_small_model_640.onnx" \
    "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model" \
    "$ROOT/models/ncnn/legacy_small_model_ultralytics_ncnn_model"; do
    if [ -e "$model" ]; then
      safe_name="$(basename "$model" | tr '. ' '__')"
      if ! bash "$ROOT/scripts/07_validate_map.sh" \
        --model "$model" \
        --data "$ROOT/datasets/real_val/data.yaml" \
        --imgsz "${IMGSZ:-640}" \
        --batch 1 \
        --device cpu \
        --workers 0 \
        --json "$ROOT/results/json/val_real_${safe_name}.json" \
        --csv "$VAL_CSV"; then
        log_cmd "validation failed for $model; continue with remaining candidates"
      fi
    fi
  done
fi

bash "$ROOT/scripts/20_benchmark_real_video.sh" \
  --source "$REAL_VIDEO" \
  --fallback-source "$ROOT/videos/input/contest_desc_demo.mp4" \
  --imgsz "${IMGSZ:-640}" \
  --threads-list "${THREADS_LIST:-1,2,4,8}" \
  --repeats "${REPEATS:-3}" \
  --max-frames "${MAX_FRAMES:-30}"

if [ -f "$ROOT/models/onnx/yolo11n_640.onnx" ] && \
   [ -f "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" ] && \
   [ -f "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin" ]; then
  if ! bash "$ROOT/scripts/21_compare_ort_ncnn.sh" \
    --ort-model "$ROOT/models/onnx/yolo11n_640.onnx" \
    --ncnn-param "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" \
    --ncnn-bin "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin" \
    --input-size "${IMGSZ:-640}" \
    --threads "${THREADS:-8}" \
    --source-image "$ROOT/datasets/calib/contest_desc.jpg" \
    --ncnn-model-dir "$ROOT/models/ncnn/yolo11n_ultralytics_ncnn_model"; then
    log_cmd "ORT-vs-NCNN comparison failed; inspect build/ncnn_runner and results logs"
  fi
fi

bash "$ROOT/scripts/10_make_figures.sh" \
  --input-dir "$ROOT/results/raw_csv" \
  --output "$ROOT/results/figures/benchmark_summary.md"

log_cmd "next iteration complete"

