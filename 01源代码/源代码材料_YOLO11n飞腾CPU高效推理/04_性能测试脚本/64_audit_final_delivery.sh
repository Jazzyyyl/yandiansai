#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/final_delivery_audit.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/final_delivery_artifact_manifest.csv}"
OUT_MD="${OUT_MD:-docs/report/final_delivery_audit.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/final_delivery_audit.py" \
  --out-json "$OUT_JSON" \
  --out-csv "$OUT_CSV" \
  --out-md "$OUT_MD" \
  --perlevel-yuv-json "${PERLEVEL_YUV_JSON:-results/json/perlevel_yuv_direct_video_gate_100f.json}" \
  --perlevel-yuv-md "${PERLEVEL_YUV_MD:-docs/report/perlevel_yuv_direct_video_gate_100f.md}" \
  --perlevel-yuv-output-json "${PERLEVEL_YUV_OUTPUT_JSON:-results/json/perlevel_yuv_direct_video_output_100f.json}" \
  --perlevel-yuv-output-md "${PERLEVEL_YUV_OUTPUT_MD:-docs/report/perlevel_yuv_direct_video_output_100f.md}"

