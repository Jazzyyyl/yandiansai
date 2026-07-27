#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

"$PYTHON_BIN" "$ROOT/src/export_ncnn/export_ultralytics_ncnn.py" "$@"

