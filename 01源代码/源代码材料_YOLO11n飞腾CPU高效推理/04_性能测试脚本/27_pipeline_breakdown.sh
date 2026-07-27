#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/pipeline_breakdown_report.py" "$@"

