#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/bottleneck_map.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/bottleneck_map_targets.csv}"
OUT_MD="${OUT_MD:-docs/report/bottleneck_map.md}"

"$PYTHON_BIN" "$ROOT/src/analysis/bottleneck_map.py" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD" \
  "$@"

echo "bottleneck map: $OUT_MD"

