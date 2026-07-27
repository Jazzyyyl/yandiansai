#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

THREAD_LIST="${THREAD_LIST:-1 2 4 8}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-0}"
IMGSZ="${IMGSZ:-640}"
PACKING="${PACKING:-1}"
PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_exact_profiled}"
PROFILED_NCNN_BUILD="${PROFILED_NCNN_BUILD:-$PROFILED_NCNN_ROOT/build-cpu-profiled}"
PROFILED_RUNNER_BUILD="${PROFILED_RUNNER_BUILD:-$ROOT/build/ncnn_runner_exact}"
RUNNER="${RUNNER:-$PROFILED_RUNNER_BUILD/ncnn_infer_bench}"
BUILD="${BUILD:-0}"

if [[ ! -x "$RUNNER" || "$BUILD" == "1" ]]; then
  log_cmd "build exact profiled runner before thread matrix"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" \
  PROFILED_NCNN_BUILD="$PROFILED_NCNN_BUILD" \
  PROFILED_RUNNER_BUILD="$PROFILED_RUNNER_BUILD" \
  RUNNER="$RUNNER" \
  RUNS=1 WARMUP=0 THREADS=8 BUILD=1 \
  bash "$ROOT/scripts/180_run_ncnn_conv_exact_profile.sh"
fi

for t in $THREAD_LIST; do
  log_cmd "run exact convolution profile thread=$t"
  THREADS="$t" \
  RUNS="$RUNS" \
  WARMUP="$WARMUP" \
  IMGSZ="$IMGSZ" \
  PACKING="$PACKING" \
  BUILD=0 \
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" \
  PROFILED_NCNN_BUILD="$PROFILED_NCNN_BUILD" \
  PROFILED_RUNNER_BUILD="$PROFILED_RUNNER_BUILD" \
  RUNNER="$RUNNER" \
  RAW_JSON="results/json/ncnn_conv_exact_thread_t${t}_raw.json" \
  SUMMARY_JSON="results/json/ncnn_conv_exact_thread_t${t}_summary.json" \
  ALL_CSV="results/raw_csv/ncnn_conv_exact_thread_t${t}_all.csv" \
  SOURCE_MD="docs/report/ncnn_conv_exact_thread_t${t}_source_timer.md" \
  OUT_JSON="results/json/ncnn_conv_exact_thread_t${t}.json" \
  CSV="results/raw_csv/ncnn_conv_exact_thread_t${t}_rows.csv" \
  EXACT_CSV="results/raw_csv/ncnn_conv_exact_thread_t${t}_exact.csv" \
  BRANCH_CSV="results/raw_csv/ncnn_conv_exact_thread_t${t}_by_branch.csv" \
  MD="docs/report/ncnn_conv_exact_thread_t${t}.md" \
  bash "$ROOT/scripts/180_run_ncnn_conv_exact_profile.sh" --no-build
done

log_cmd "summarize exact convolution thread matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_conv_exact_thread_matrix.py" \
  --root "$ROOT/results/json" \
  --pattern "ncnn_conv_exact_thread_t*.json" \
  --source-dir "$ROOT/results/json" \
  --baseline-thread 8 \
  --json "$ROOT/results/json/ncnn_conv_exact_thread_matrix.json" \
  --md "$ROOT/docs/report/ncnn_conv_exact_thread_matrix.md" \
  --csv "$ROOT/results/raw_csv/ncnn_conv_exact_thread_matrix.csv"

echo "thread matrix json: results/json/ncnn_conv_exact_thread_matrix.json"
echo "thread matrix md: docs/report/ncnn_conv_exact_thread_matrix.md"
echo "thread matrix csv: results/raw_csv/ncnn_conv_exact_thread_matrix.csv"

