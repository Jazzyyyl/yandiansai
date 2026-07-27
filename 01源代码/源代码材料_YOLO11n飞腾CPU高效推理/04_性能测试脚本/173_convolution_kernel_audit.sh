#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/convolution_kernel_optimization_audit.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/convolution_kernel_library_fit.csv}"
OUT_MD="${OUT_MD:-docs/report/convolution_kernel_optimization_audit.md}"

log_cmd "write convolution kernel optimization audit"
"$PYTHON_BIN" "$ROOT/src/analysis/convolution_kernel_optimization_audit.py" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "convolution audit json: $OUT_JSON"
echo "convolution audit csv: $OUT_CSV"
echo "convolution audit md: $OUT_MD"

