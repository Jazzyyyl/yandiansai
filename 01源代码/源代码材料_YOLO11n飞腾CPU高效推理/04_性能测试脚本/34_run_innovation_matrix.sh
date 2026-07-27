#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILE_JSON="${PROFILE_JSON:-results/json/ncnn_param_profile_yolo11n.json}"
NMS_JSON="${NMS_JSON:-results/json/nms_real_bench.json}"
CANDIDATE_JSON="${CANDIDATE_JSON:-results/json/real_nms_candidates.json}"
RUNTIME_JSON="${RUNTIME_JSON:-results/json/ncnn_runtime_options_yolo11n.json}"
SUMMARY_MD="${SUMMARY_MD:-docs/report/core_innovation_summary.md}"

log_cmd "Track C: NCNN static layer/operator profile"
bash "$ROOT/scripts/30_profile_ncnn_layers.sh" \
  --json "$PROFILE_JSON" \
  --csv results/raw_csv/ncnn_param_profile_yolo11n.csv \
  --md docs/report/ncnn_layer_profile.md

log_cmd "Track A: real-candidate scalar vs NEON postprocess benchmark"
bash "$ROOT/scripts/31_benchmark_postprocess_neon.sh" \
  --limit "${NMS_IMAGE_LIMIT:-20}" \
  --conf "${NMS_CONF:-0.001}" \
  --topk "${NMS_TOPK:-1200}" \
  --threads "${NMS_DUMP_THREADS:-8}"

log_cmd "Track C: NCNN runtime packing/thread options"
bash "$ROOT/scripts/32_benchmark_ncnn_runtime_options.sh" \
  --json "$RUNTIME_JSON" \
  --csv results/raw_csv/ncnn_runtime_options_yolo11n.csv \
  --md docs/report/ncnn_runtime_options.md \
  --threads-list "${RUNTIME_THREADS_LIST:-1,2,4,6,8}" \
  --packing-list "${RUNTIME_PACKING_LIST:-0,1}" \
  --runs "${RUNTIME_RUNS:-30}" \
  --warmup "${RUNTIME_WARMUP:-5}"

log_cmd "Innovation decision summary"
"$PYTHON_BIN" "$ROOT/src/analysis/core_innovation_report.py" \
  --profile-json "$PROFILE_JSON" \
  --nms-json "$NMS_JSON" \
  --candidate-json "$CANDIDATE_JSON" \
  --runtime-json "$RUNTIME_JSON" \
  --md "$SUMMARY_MD"

echo "summary md: $SUMMARY_MD"

