#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROBE_JSON="${PROBE_JSON:-results/json/phytium_library_probe.json}"
OUT_JSON="${OUT_JSON:-results/json/phytium_accel_gate.json}"
OUT_MD="${OUT_MD:-docs/report/phytium_accel_gate.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe-json) PROBE_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_MD")"

if [[ ! -f "$PROBE_JSON" ]]; then
  log_cmd "probe json missing; run Phytium library probe first"
  bash "$ROOT/scripts/151_probe_phytium_libs.sh" --json "$PROBE_JSON"
fi

log_cmd "build Phytium acceleration promotion gate"
"$PYTHON_BIN" "$ROOT/src/analysis/phytium_accel_gate.py" \
  --probe-json "$PROBE_JSON" \
  --json "$OUT_JSON" \
  --md "$OUT_MD"

echo "phytium accel gate json: $OUT_JSON"
echo "phytium accel gate md: $OUT_MD"

