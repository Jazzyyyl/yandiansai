#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
IMGSZ="${IMGSZ:-576}"
REGMAXES="${REGMAXES:-12,12,12}"
RP_RANGES="${RP_RANGES:-0,15,15}"
CENTERS="${CENTERS:-}"
OUT_JSON="${OUT_JSON:-results/json/d3_perlevel_all12_detectcal_tail_contract.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_perlevel_all12_detectcal_tail_contract.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_perlevel_all12_detectcal_tail_contract.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --imgsz|--input-size) IMGSZ="$2"; shift 2 ;;
    --regmaxes) REGMAXES="$2"; shift 2 ;;
    --rp-ranges) RP_RANGES="$2"; shift 2 ;;
    --centers) CENTERS="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/d3_perlevel_tail_contract.py" \
  --param "$PARAM" \
  --input-size "$IMGSZ" \
  --regmaxes "$REGMAXES" \
  --rp-ranges "$RP_RANGES" \
  --centers "$CENTERS" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 per-level tail contract json: $OUT_JSON"
echo "D3 per-level tail contract csv: $OUT_CSV"
echo "D3 per-level tail contract md: $OUT_MD"

