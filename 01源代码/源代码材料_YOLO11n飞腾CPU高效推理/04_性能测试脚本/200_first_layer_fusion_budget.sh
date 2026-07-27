#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

YUV_REPEAT_JSON="${YUV_REPEAT_JSON:-results/json/ffmpeg_yuv420p_direct_video_e2e_neon_omp8_repeat_summary.json}"
TAIL_TAP2_JSON="${TAIL_TAP2_JSON:-results/json/first_layer_tail_subgraph_tap2.json}"
TARGET_SPEEDUP="${TARGET_SPEEDUP:-1.02}"
OUT_JSON="${OUT_JSON:-results/json/first_layer_fusion_budget.json}"
CSV="${CSV:-results/raw_csv/first_layer_fusion_budget.csv}"
MD="${MD:-docs/report/first_layer_fusion_budget.md}"

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

"$PYTHON_BIN" "$ROOT/src/analysis/first_layer_fusion_budget.py" \
  --yuv-repeat-json "$YUV_REPEAT_JSON" \
  --tail-tap2-json "$TAIL_TAP2_JSON" \
  --target-speedup "$TARGET_SPEEDUP" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "first-layer fusion budget report: $MD"

