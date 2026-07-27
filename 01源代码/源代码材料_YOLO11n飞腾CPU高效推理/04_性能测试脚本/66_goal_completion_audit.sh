#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_JSON="${OUT_JSON:-results/json/goal_completion_audit.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/goal_completion_audit.csv}"
OUT_MD="${OUT_MD:-docs/report/goal_completion_audit.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/goal_completion_audit.py" \
  --out-json "$OUT_JSON" \
  --out-csv "$OUT_CSV" \
  --out-md "$OUT_MD"

