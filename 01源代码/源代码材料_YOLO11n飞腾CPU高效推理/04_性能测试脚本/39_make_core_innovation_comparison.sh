#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/core_innovation_comparison.py" \
  --runtime-video-json "${RUNTIME_VIDEO_JSON:-results/json/ncnn_runtime_options_yolo11n_video_tensors.json}" \
  --runtime-real-json "${RUNTIME_REAL_JSON:-results/json/ncnn_runtime_options_yolo11n_real_tensors.json}" \
  --graph-json "${GRAPH_JSON:-results/json/graph_innovation_yolo11n.json}" \
  --candidate-pruning-json "${PRUNING_JSON:-results/json/candidate_pruning_experiment.json}" \
  --input-size-json "${INPUT_SIZE_JSON:-results/json/input_size_ladder_summary.json}" \
  --winograd-n88-json "${WINOGRAD_N88_JSON:-results/json/winograd_n88_delivery_candidate.json}" \
  --perlevel-yuv-json "${PERLEVEL_YUV_JSON:-results/json/perlevel_yuv_direct_video_gate_100f.json}" \
  --perlevel-yuv-output-json "${PERLEVEL_YUV_OUTPUT_JSON:-results/json/perlevel_yuv_direct_video_output_100f.json}" \
  --val-csv "${VAL_CSV:-results/raw_csv/val_coco2017_matrix.csv}" \
  --video-csv "${VIDEO_CSV:-results/raw_csv/video_benchmark_real_100f.csv}" \
  --json "${OUT_JSON:-results/json/core_innovation_comparison.json}" \
  --csv "${OUT_CSV:-results/raw_csv/core_innovation_comparison.csv}" \
  --md "${OUT_MD:-docs/report/core_innovation_comparison.md}"

