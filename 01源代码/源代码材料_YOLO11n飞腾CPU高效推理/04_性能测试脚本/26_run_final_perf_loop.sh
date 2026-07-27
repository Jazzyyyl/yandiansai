#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE="${SOURCE:-videos/input/real/contest_desc_demo.mp4}"
FALLBACK_SOURCE="${FALLBACK_SOURCE:-videos/input/contest_desc_demo.mp4}"
MAX_FRAMES="${MAX_FRAMES:-100}"
REPEATS="${REPEATS:-3}"
THREADS_LIST="${THREADS_LIST:-1,2,4,6,8}"
IMGSZ="${IMGSZ:-640}"
WARMUP="${WARMUP:-3}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
DEFAULT_ROUTE="${DEFAULT_ROUTE:-yolo11n_ncnn_fp32}"
RUN_CONSISTENCY="${RUN_CONSISTENCY:-1}"
CONSISTENCY_LIMIT="${CONSISTENCY_LIMIT:-20}"

VIDEO_JSON="${VIDEO_JSON:-results/json/video_benchmark_real_final.json}"
VIDEO_CSV="${VIDEO_CSV:-results/raw_csv/video_benchmark_real_final.csv}"
VIDEO_MD="${VIDEO_MD:-docs/report/video_benchmark_real.md}"

log_cmd "P14 video benchmark matrix"
bash "$ROOT/scripts/20_benchmark_real_video.sh" \
  --source "$SOURCE" \
  --fallback-source "$FALLBACK_SOURCE" \
  --imgsz "$IMGSZ" \
  --threads-list "$THREADS_LIST" \
  --repeats "$REPEATS" \
  --max-frames "$MAX_FRAMES" \
  --warmup "$WARMUP" \
  --conf "$CONF" \
  --iou "$IOU" \
  --json "$VIDEO_JSON" \
  --csv "$VIDEO_CSV" \
  --md "$VIDEO_MD" \
  --default-route "$DEFAULT_ROUTE" \
  --candidate "legacy_small_model_ort_fp32,ort,models/onnx/legacy_small_model_640.onnx,fp32,numpy"

log_cmd "P15/P16 thread and pipeline reports"
bash "$ROOT/scripts/27_pipeline_breakdown.sh" --csv "$VIDEO_CSV"

if [ "$RUN_CONSISTENCY" = "1" ]; then
  log_cmd "P17 ORT vs NCNN batch consistency"
  bash "$ROOT/scripts/28_compare_ort_ncnn_batch.sh" --limit "$CONSISTENCY_LIMIT" --threads 8
else
  log_cmd "skip consistency check: RUN_CONSISTENCY=$RUN_CONSISTENCY"
fi

log_cmd "P18 innovation summary"
bash "$ROOT/scripts/29_make_innovation_summary.sh" \
  --video-json "$VIDEO_JSON" \
  --thread-json results/json/thread_affinity_optimization.json \
  --breakdown-json results/json/pipeline_stage_breakdown.json

log_cmd "final performance loop complete"

