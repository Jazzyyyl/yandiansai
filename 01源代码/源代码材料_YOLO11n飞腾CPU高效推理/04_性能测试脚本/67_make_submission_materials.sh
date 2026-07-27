#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-docs/submission}"
SUMMARY_JSON="${SUMMARY_JSON:-results/json/submission_materials_summary.json}"
REQUIREMENT_CSV="${REQUIREMENT_CSV:-results/raw_csv/submission_requirement_matrix.csv}"
CLAIM_CSV="${CLAIM_CSV:-results/raw_csv/submission_story_claims.csv}"
AUDIT_JSON="${AUDIT_JSON:-results/json/submission_materials_audit.json}"
AUDIT_MD="${AUDIT_MD:-docs/submission/submission_materials_audit.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --summary-json) SUMMARY_JSON="$2"; shift 2 ;;
    --requirement-csv) REQUIREMENT_CSV="$2"; shift 2 ;;
    --claim-csv) CLAIM_CSV="$2"; shift 2 ;;
    --audit-json) AUDIT_JSON="$2"; shift 2 ;;
    --audit-md) AUDIT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/submission_materials_builder.py" \
  --out-dir "$OUT_DIR" \
  --summary-json "$SUMMARY_JSON" \
  --requirement-csv "$REQUIREMENT_CSV" \
  --claim-csv "$CLAIM_CSV" \
  --audit-json "$AUDIT_JSON" \
  --audit-md "$AUDIT_MD"

