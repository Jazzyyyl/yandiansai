#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

EVIDENCE_JSON="${EVIDENCE_JSON:-results/json/final_evidence_package.json}"
BRIEF_MD="${BRIEF_MD:-docs/report/final_competition_brief.md}"
QNA_MD="${QNA_MD:-docs/report/final_defense_qna.md}"
SLIDES_MD="${SLIDES_MD:-docs/report/final_ppt_outline.md}"
CLAIMS_CSV="${CLAIMS_CSV:-results/raw_csv/final_defense_key_claims.csv}"
OUT_JSON="${OUT_JSON:-results/json/final_defense_materials.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --evidence-json) EVIDENCE_JSON="$2"; shift 2 ;;
    --brief-md) BRIEF_MD="$2"; shift 2 ;;
    --qna-md) QNA_MD="$2"; shift 2 ;;
    --slides-md) SLIDES_MD="$2"; shift 2 ;;
    --claims-csv) CLAIMS_CSV="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/final_defense_materials.py" \
  --evidence-json "$EVIDENCE_JSON" \
  --brief-md "$BRIEF_MD" \
  --qna-md "$QNA_MD" \
  --slides-md "$SLIDES_MD" \
  --claims-csv "$CLAIMS_CSV" \
  --out-json "$OUT_JSON"

