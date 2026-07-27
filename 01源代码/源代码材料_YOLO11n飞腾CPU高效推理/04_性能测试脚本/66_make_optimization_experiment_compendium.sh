#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_MD="${OUT_MD:-docs/report/optimization_experiment_compendium.md}"
OUT_JSON="${OUT_JSON:-results/json/optimization_experiment_compendium.json}"
EVIDENCE_CSV="${EVIDENCE_CSV:-results/raw_csv/optimization_experiment_evidence_index.csv}"
ARCHIVE_MD="${ARCHIVE_MD:-docs/report/experiment_archive_index.md}"
ARCHIVE_JSON="${ARCHIVE_JSON:-results/json/experiment_archive_index.json}"
ARCHIVE_CSV="${ARCHIVE_CSV:-results/raw_csv/experiment_archive_index.csv}"
TIMELINE_CSV="${TIMELINE_CSV:-results/raw_csv/experiment_timeline_index.csv}"
BLUEPRINT_MD="${BLUEPRINT_MD:-docs/report/delivery_writing_blueprint.md}"
BLUEPRINT_JSON="${BLUEPRINT_JSON:-results/json/delivery_writing_blueprint.json}"
CLAIM_CSV="${CLAIM_CSV:-results/raw_csv/delivery_claim_register.csv}"
MATERIALS_AUDIT_MD="${MATERIALS_AUDIT_MD:-docs/report/materials_completion_audit.md}"
MATERIALS_AUDIT_JSON="${MATERIALS_AUDIT_JSON:-results/json/materials_completion_audit.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --md) OUT_MD="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --evidence-csv) EVIDENCE_CSV="$2"; shift 2 ;;
    --archive-md) ARCHIVE_MD="$2"; shift 2 ;;
    --archive-json) ARCHIVE_JSON="$2"; shift 2 ;;
    --archive-csv) ARCHIVE_CSV="$2"; shift 2 ;;
    --timeline-csv) TIMELINE_CSV="$2"; shift 2 ;;
    --blueprint-md) BLUEPRINT_MD="$2"; shift 2 ;;
    --blueprint-json) BLUEPRINT_JSON="$2"; shift 2 ;;
    --claim-csv) CLAIM_CSV="$2"; shift 2 ;;
    --materials-audit-md) MATERIALS_AUDIT_MD="$2"; shift 2 ;;
    --materials-audit-json) MATERIALS_AUDIT_JSON="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/experiment_archive_index.py" \
  --out-md "$ARCHIVE_MD" \
  --out-json "$ARCHIVE_JSON" \
  --out-csv "$ARCHIVE_CSV" \
  --timeline-csv "$TIMELINE_CSV"

"$PYTHON_BIN" "$ROOT/src/analysis/delivery_writing_blueprint.py" \
  --archive-json "$ARCHIVE_JSON" \
  --out-md "$BLUEPRINT_MD" \
  --out-json "$BLUEPRINT_JSON" \
  --claim-csv "$CLAIM_CSV"

"$PYTHON_BIN" "$ROOT/src/analysis/optimization_experiment_compendium.py" \
  --out-md "$OUT_MD" \
  --out-json "$OUT_JSON" \
  --evidence-csv "$EVIDENCE_CSV" \
  --archive-json "$ARCHIVE_JSON" \
  --archive-md "$ARCHIVE_MD" \
  --archive-csv "$ARCHIVE_CSV" \
  --timeline-csv "$TIMELINE_CSV"

"$PYTHON_BIN" "$ROOT/src/analysis/materials_completion_audit.py" \
  --out-md "$MATERIALS_AUDIT_MD" \
  --out-json "$MATERIALS_AUDIT_JSON"

