#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

FINAL_ROUTE_JSON="${FINAL_ROUTE_JSON:-results/json/final_route_profiles.json}"
TAIL301_JSON="${TAIL301_JSON:-results/json/mainline_tail301_regression.json}"
D2_JSON="${D2_JSON:-results/json/d2_preprocess_e2e_repeat.json}"
ACCURACY_GATE_JSON="${ACCURACY_GATE_JSON:-results/json/accuracy_gate_coco_val2017_full.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_baseline_freeze.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_baseline_freeze.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_baseline_freeze.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --final-route-json) FINAL_ROUTE_JSON="$2"; shift 2 ;;
    --tail301-json) TAIL301_JSON="$2"; shift 2 ;;
    --d2-json) D2_JSON="$2"; shift 2 ;;
    --accuracy-gate-json) ACCURACY_GATE_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "freeze D3 model-structure baseline"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_baseline_freeze.py" \
  --final-route-json "$FINAL_ROUTE_JSON" \
  --tail301-json "$TAIL301_JSON" \
  --d2-json "$D2_JSON" \
  --accuracy-gate-json "$ACCURACY_GATE_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 baseline json: $OUT_JSON"
echo "D3 baseline csv: $OUT_CSV"
echo "D3 baseline md: $OUT_MD"

