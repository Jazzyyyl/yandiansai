#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
FORCE_DUMP="${FORCE_DUMP:-0}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"

dump_if_needed() {
  local size="$1"
  local bin="$2"
  local meta="$3"
  if [[ "$FORCE_DUMP" == "1" || ! -f "$bin" || ! -f "$meta" ]]; then
    log_cmd "dump video tensors size=$size from $SOURCE_VIDEO"
    "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
      --source-video "$SOURCE_VIDEO" \
      --out-bin "$bin" \
      --json "$meta" \
      --limit "$TENSOR_LIMIT" \
      --frame-stride "$FRAME_STRIDE" \
      --imgsz "$size"
  fi
}

dump_if_needed 640 "results/ablation/ncnn_video_input_tensors.bin" "results/json/ncnn_video_input_tensors.json"
dump_if_needed 576 "results/ablation/ncnn_video_input_tensors_img576.bin" "results/json/ncnn_video_input_tensors_img576.json"

OUT_JSON="results/json/r3_tail_decode_video_tensor_e2e.json" \
OUT_CSV="results/raw_csv/r3_tail_decode_video_tensor_e2e.csv" \
OUT_MD="docs/report/r3_tail_decode_video_tensor_e2e.md" \
THREADS="$THREADS" PACKING="$PACKING" RUNS="$RUNS" WARMUP="$WARMUP" \
bash "$ROOT/scripts/82_r3_tail_decode_fast_matrix.sh"

echo "tail decode video-tensor e2e: docs/report/r3_tail_decode_video_tensor_e2e.md"

