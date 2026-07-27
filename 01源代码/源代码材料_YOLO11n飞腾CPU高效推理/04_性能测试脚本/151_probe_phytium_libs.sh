#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_video_e2e}"
OUT_JSON="${OUT_JSON:-results/json/phytium_library_probe.json}"
OUT_MD="${OUT_MD:-docs/report/phytium_library_probe.md}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner) RUNNER="$2"; shift 2 ;;
    --extra-root) EXTRA_ARGS+=(--extra-root "$2"); shift 2 ;;
    --include-dir) EXTRA_ARGS+=(--include-dir "$2"); shift 2 ;;
    --lib-dir) EXTRA_ARGS+=(--lib-dir "$2"); shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_MD")"

log_cmd "probe Phytium VSIPL-FT / VML-FT / OpenAMP / Jailhouse availability"
"$PYTHON_BIN" "$ROOT/src/analysis/phytium_library_probe.py" \
  --runner "$RUNNER" \
  "${EXTRA_ARGS[@]}" \
  --json "$OUT_JSON" \
  --md "$OUT_MD"

echo "phytium library probe json: $OUT_JSON"
echo "phytium library probe md: $OUT_MD"

