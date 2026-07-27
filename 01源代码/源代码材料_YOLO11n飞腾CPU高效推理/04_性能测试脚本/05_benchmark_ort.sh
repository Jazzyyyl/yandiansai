#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

"$PYTHON_BIN" "$ROOT/src/runtime_ort/benchmark_ort.py" "$@"

