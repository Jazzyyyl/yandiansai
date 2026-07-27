#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner_profiled/ncnn_infer_bench}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-0}"

PARAM_640="${PARAM_640:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN_640="${BIN_640:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_640="${INPUT_640:-results/ablation/ncnn_video_input_tensors.bin}"

PARAM_576="${PARAM_576:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param}"
BIN_576="${BIN_576:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_576="${INPUT_576:-results/ablation/ncnn_video_input_tensors_img576.bin}"

if [[ ! -x "$RUNNER" ]]; then
  echo "missing profiled runner: $RUNNER" >&2
  echo "run scripts/75_build_ncnn_profiled.sh first" >&2
  exit 2
fi

log_cmd "run source timers for YOLO11n 640"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_source_timer_report.py" \
  --bench "$RUNNER" \
  --param "$PARAM_640" \
  --bin "$BIN_640" \
  --input-bin "$INPUT_640" \
  --input-size 640 \
  --label yolo11n_640 \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --raw-json results/json/ncnn_source_timers_yolo11n_640_raw.json \
  --summary-json results/json/ncnn_source_timers_yolo11n_640.json \
  --csv results/raw_csv/ncnn_source_timers_yolo11n_640.csv \
  --md docs/report/ncnn_source_timer_profile_640.md

log_cmd "run source timers for YOLO11n 576"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_source_timer_report.py" \
  --bench "$RUNNER" \
  --param "$PARAM_576" \
  --bin "$BIN_576" \
  --input-bin "$INPUT_576" \
  --input-size 576 \
  --label yolo11n_576 \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --raw-json results/json/ncnn_source_timers_yolo11n_576_raw.json \
  --summary-json results/json/ncnn_source_timers_yolo11n_576.json \
  --csv results/raw_csv/ncnn_source_timers_yolo11n_576.csv \
  --md docs/report/ncnn_source_timer_profile_576.md

log_cmd "summarize source timer matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_source_timer_matrix_summary.py" \
  --profile yolo11n_640:results/json/ncnn_source_timers_yolo11n_640.json \
  --profile yolo11n_576:results/json/ncnn_source_timers_yolo11n_576.json \
  --json results/json/ncnn_source_timer_matrix_summary.json \
  --csv results/raw_csv/ncnn_source_timer_matrix.csv \
  --md docs/report/ncnn_source_optimization_decision.md

echo "source timer matrix: docs/report/ncnn_source_optimization_decision.md"

