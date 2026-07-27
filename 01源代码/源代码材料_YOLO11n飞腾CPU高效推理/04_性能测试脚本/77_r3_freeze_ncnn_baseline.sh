#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-$ROOT/build/ncnn_runner/ncnn_infer_bench}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
ALLOW_MISSING="${ALLOW_MISSING:-0}"
OUT_JSON="${OUT_JSON:-results/json/r3_baseline_ncnn_matrix.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/r3_baseline_ncnn_matrix.csv}"
OUT_MD="${OUT_MD:-docs/report/r3_baseline_freeze.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --allow-missing) ALLOW_MISSING=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build baseline NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

args=(
  --runner "$RUNNER"
  --threads-list "$THREADS_LIST"
  --packing-list "$PACKING_LIST"
  --runs "$RUNS"
  --warmup "$WARMUP"
  --json "$OUT_JSON"
  --csv "$OUT_CSV"
  --md "$OUT_MD"
)
if [[ "$ALLOW_MISSING" == "1" ]]; then
  args+=(--allow-missing)
fi

log_cmd "freeze R3 NCNN baseline"
"$PYTHON_BIN" "$ROOT/src/analysis/r3_baseline_freeze.py" "${args[@]}"

echo "R3 baseline json: $OUT_JSON"
echo "R3 baseline csv: $OUT_CSV"
echo "R3 baseline md: $OUT_MD"

