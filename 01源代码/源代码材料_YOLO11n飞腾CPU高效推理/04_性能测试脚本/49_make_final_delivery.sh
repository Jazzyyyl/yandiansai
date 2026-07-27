#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/final_route_profiles.json}"
OUT_MD="${OUT_MD:-docs/report/final_route_profiles.md}"
WINOGRAD_N88_JSON="${WINOGRAD_N88_JSON:-results/json/winograd_n88_delivery_candidate.json}"
WINOGRAD_N88_MD="${WINOGRAD_N88_MD:-docs/report/winograd_n88_delivery_candidate.md}"
PERLEVEL_YUV_JSON="${PERLEVEL_YUV_JSON:-results/json/perlevel_yuv_direct_video_gate_100f.json}"
PERLEVEL_YUV_MD="${PERLEVEL_YUV_MD:-docs/report/perlevel_yuv_direct_video_gate_100f.md}"
PERLEVEL_YUV_OUTPUT_JSON="${PERLEVEL_YUV_OUTPUT_JSON:-results/json/perlevel_yuv_direct_video_output_100f.json}"
PERLEVEL_YUV_OUTPUT_MD="${PERLEVEL_YUV_OUTPUT_MD:-docs/report/perlevel_yuv_direct_video_output_100f.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/winograd_n88_delivery_report.py" \
  --out-json "$WINOGRAD_N88_JSON" \
  --md "$WINOGRAD_N88_MD"

"$PYTHON_BIN" "$ROOT/src/analysis/final_route_profiles.py" \
  --json "$OUT_JSON" \
  --md "$OUT_MD" \
  --winograd-n88-json "$WINOGRAD_N88_JSON" \
  --winograd-n88-md "$WINOGRAD_N88_MD" \
  --perlevel-yuv-json "$PERLEVEL_YUV_JSON" \
  --perlevel-yuv-md "$PERLEVEL_YUV_MD" \
  --perlevel-yuv-output-json "$PERLEVEL_YUV_OUTPUT_JSON" \
  --perlevel-yuv-output-md "$PERLEVEL_YUV_OUTPUT_MD"

echo "final delivery json: $OUT_JSON"
echo "final delivery md: $OUT_MD"

