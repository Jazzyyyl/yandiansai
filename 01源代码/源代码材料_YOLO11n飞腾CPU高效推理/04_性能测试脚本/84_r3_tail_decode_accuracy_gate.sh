#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_decode_accuracy_gate.py" \
  --benchmark-csv "results/raw_csv/r3_tail_decode_fast_benchmark.csv" \
  --json "results/json/r3_tail_decode_accuracy_gate.json" \
  --csv "results/raw_csv/r3_tail_decode_accuracy_gate.csv" \
  --md "docs/report/r3_tail_decode_accuracy_gate.md"

echo "tail decode accuracy readiness gate: docs/report/r3_tail_decode_accuracy_gate.md"

