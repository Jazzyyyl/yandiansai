#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

bash "$ROOT/scripts/15_build_ncnn_runner.sh"

"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_runtime_options_matrix.py" "$@"

