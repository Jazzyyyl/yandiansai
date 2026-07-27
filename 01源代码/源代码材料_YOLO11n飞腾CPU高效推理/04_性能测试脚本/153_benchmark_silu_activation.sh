#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_activation_bench}"
OUT_JSON="${OUT_JSON:-results/json/silu_activation_neon_microbench.json}"
OUT_MD="${OUT_MD:-docs/report/silu_activation_neon_microbench.md}"
ELEMENTS="${ELEMENTS:-1048576}"
ITERS="${ITERS:-100}"
REPEATS="${REPEATS:-5}"
DIST="${DIST:-activation_like}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --elements) ELEMENTS="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --dist) DIST="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_MD")"

log_cmd "build native NCNN runner with activation bench"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run SiLU activation NEON microbench"
"$RUNNER" \
  --elements "$ELEMENTS" \
  --iters "$ITERS" \
  --repeats "$REPEATS" \
  --dist "$DIST" \
  > "$OUT_JSON"

log_cmd "write SiLU activation microbench report"
"$PYTHON_BIN" "$ROOT/src/analysis/silu_activation_microbench_report.py" \
  --json "$OUT_JSON" \
  --md "$OUT_MD"

echo "SiLU activation microbench json: $OUT_JSON"
echo "SiLU activation microbench md: $OUT_MD"

