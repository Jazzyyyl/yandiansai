#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BENCH="${BENCH:-build/ncnn_runner/phytium_mathlib_microbench}"
OUT_JSON="${OUT_JSON:-results/json/phytium_mathlib_microbench.json}"
OUT_MD="${OUT_MD:-docs/report/phytium_mathlib_microbench.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench) BENCH="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_MD")"

if [[ ! -x "$BENCH" ]]; then
  log_cmd "mathlib microbench missing; build native runner first"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

log_cmd "run Phytium VML/math microbench"
"$BENCH" > "$OUT_JSON"

log_cmd "write Phytium VML/math microbench report"
"$PYTHON_BIN" "$ROOT/src/analysis/phytium_mathlib_microbench_report.py" \
  --json "$OUT_JSON" \
  --md "$OUT_MD"

echo "phytium mathlib microbench json: $OUT_JSON"
echo "phytium mathlib microbench md: $OUT_MD"

