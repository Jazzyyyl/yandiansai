#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/first_layer_fusion_feasibility.json}"
CSV="${CSV:-results/raw_csv/first_layer_fusion_feasibility.csv}"
MD="${MD:-docs/report/first_layer_fusion_feasibility.md}"

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

log_cmd "generate first-layer preprocess+conv fusion feasibility report"
"$PYTHON_BIN" "$ROOT/src/analysis/first_layer_fusion_feasibility.py" \
  --root "$ROOT" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "first-layer fusion feasibility report: $MD"

