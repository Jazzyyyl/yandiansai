#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/cpp_postprocess}"
cmake -S "$ROOT/src/cpp_postprocess" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --config Release --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
echo "built: $BUILD_DIR/nms_bench"

