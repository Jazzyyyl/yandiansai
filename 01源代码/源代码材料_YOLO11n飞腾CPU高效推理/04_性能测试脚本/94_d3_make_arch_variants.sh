#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_YAML="${SOURCE_YAML:-}"
OUT_DIR="${OUT_DIR:-models/arch/d3}"
OUT_JSON="${OUT_JSON:-results/json/d3_arch_variants_manifest.json}"
OUT_MD="${OUT_MD:-docs/report/d3_arch_variants.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-yaml) SOURCE_YAML="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

args=(--out-dir "$OUT_DIR" --json "$OUT_JSON" --md "$OUT_MD")
if [[ -n "$SOURCE_YAML" ]]; then
  args+=(--source-yaml "$SOURCE_YAML")
fi

log_cmd "generate D3 architecture variants"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_make_arch_variants.py" "${args[@]}"

echo "D3 arch manifest json: $OUT_JSON"
echo "D3 arch manifest md: $OUT_MD"

