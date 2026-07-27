#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/thread_affinity_report.py"
"$PYTHON_BIN" "$ROOT/src/analysis/innovation_summary.py" "$@"

