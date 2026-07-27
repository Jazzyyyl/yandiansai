#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILE_JSON="${PROFILE_JSON:-results/json/ncnn_conv_branch_profile_summary.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_conv_branch_decision.json}"
OUT_MD="${OUT_MD:-docs/report/ncnn_conv_branch_decision.md}"

log_cmd "write NCNN convolution branch decision"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_conv_branch_decision.py" \
  --profile-json "$PROFILE_JSON" \
  --json "$OUT_JSON" \
  --md "$OUT_MD"

echo "conv branch decision json: $OUT_JSON"
echo "conv branch decision md: $OUT_MD"

