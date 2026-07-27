#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/cpp_postprocess}"
CANDIDATE_BIN="${CANDIDATE_BIN:-$ROOT/results/ablation/real_nms_candidates.bin}"
CANDIDATE_JSON="${CANDIDATE_JSON:-$ROOT/results/json/real_nms_candidates.json}"
BENCH_JSON="${BENCH_JSON:-$ROOT/results/json/nms_real_bench.json}"
REPORT_MD="${REPORT_MD:-$ROOT/docs/report/neon_postprocess_benchmark.md}"

"$PYTHON_BIN" "$ROOT/src/analysis/dump_real_nms_candidates.py" \
  --out-bin "$CANDIDATE_BIN" \
  --json "$CANDIDATE_JSON" \
  "$@"

bash "$ROOT/scripts/13_build_cpp_postprocess.sh"

"$BUILD_DIR/nms_real_bench" \
  --input "$CANDIDATE_BIN" \
  --runs "${NMS_RUNS:-50}" \
  --iou "${NMS_IOU:-0.45}" \
  --max-keep "${NMS_MAX_KEEP:-300}" \
  > "$BENCH_JSON"

"$PYTHON_BIN" "$ROOT/src/analysis/postprocess_benchmark_report.py" \
  --bench-json "$BENCH_JSON" \
  --candidate-json "$CANDIDATE_JSON" \
  --md "$REPORT_MD"

echo "bench json: $BENCH_JSON"
echo "report md: $REPORT_MD"

