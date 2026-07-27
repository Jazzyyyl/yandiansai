#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-outputs/final_submission}"
OUT_ZIP="${OUT_ZIP:-outputs/final_submission/phytium_vision_turbo_final_submission.zip}"
MANIFEST_JSON="${MANIFEST_JSON:-results/json/final_submission_manifest.json}"
MANIFEST_CSV="${MANIFEST_CSV:-results/raw_csv/final_submission_manifest.csv}"
MANIFEST_MD="${MANIFEST_MD:-docs/report/final_submission_manifest.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --zip) OUT_ZIP="$2"; shift 2 ;;
    --manifest-json) MANIFEST_JSON="$2"; shift 2 ;;
    --manifest-csv) MANIFEST_CSV="$2"; shift 2 ;;
    --manifest-md) MANIFEST_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/make_submission_bundle.py" \
  --out-dir "$OUT_DIR" \
  --zip "$OUT_ZIP" \
  --manifest-json "$MANIFEST_JSON" \
  --manifest-csv "$MANIFEST_CSV" \
  --manifest-md "$MANIFEST_MD"

