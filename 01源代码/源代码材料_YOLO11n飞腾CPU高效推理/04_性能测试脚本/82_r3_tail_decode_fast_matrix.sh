#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
COMPARE_LIMIT="${COMPARE_LIMIT:-20}"
OUT_JSON="${OUT_JSON:-results/json/r3_tail_decode_fast_benchmark.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/r3_tail_decode_fast_benchmark.csv}"
OUT_MD="${OUT_MD:-docs/report/r3_tail_decode_fast_benchmark.md}"

log_cmd "build NCNN runner with tail decode fast path"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run tail decode fast benchmark matrix"
"$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_decode_matrix.py" \
  --runner "$ROOT/build/ncnn_runner/ncnn_tail_decode_fast" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --runs "$RUNS" \
  --warmup "$WARMUP" \
  --compare-limit "$COMPARE_LIMIT" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "tail decode fast benchmark: $OUT_MD"

