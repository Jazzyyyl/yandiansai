#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/final_evidence_package.json}"
OUT_MD="${OUT_MD:-docs/report/final_evidence_package.md}"
ROUTE_CSV="${ROUTE_CSV:-results/raw_csv/final_route_comparison.csv}"
INNOVATION_CSV="${INNOVATION_CSV:-results/raw_csv/final_innovation_matrix.csv}"
REJECTED_CSV="${REJECTED_CSV:-results/raw_csv/final_rejected_candidates.csv}"
FIGURE_DIR="${FIGURE_DIR:-results/figures/final_evidence}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --route-csv) ROUTE_CSV="$2"; shift 2 ;;
    --innovation-csv) INNOVATION_CSV="$2"; shift 2 ;;
    --rejected-csv) REJECTED_CSV="$2"; shift 2 ;;
    --figure-dir) FIGURE_DIR="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/final_evidence_package.py" \
  --out-json "$OUT_JSON" \
  --out-md "$OUT_MD" \
  --route-csv "$ROUTE_CSV" \
  --innovation-csv "$INNOVATION_CSV" \
  --rejected-csv "$REJECTED_CSV" \
  --figure-dir "$FIGURE_DIR" \
  --perlevel-yuv-json "${PERLEVEL_YUV_JSON:-results/json/perlevel_yuv_direct_video_gate_100f.json}" \
  --perlevel-yuv-output-json "${PERLEVEL_YUV_OUTPUT_JSON:-results/json/perlevel_yuv_direct_video_output_100f.json}"

