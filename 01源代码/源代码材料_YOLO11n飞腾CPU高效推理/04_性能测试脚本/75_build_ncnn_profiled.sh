#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_profiled}"
PROFILED_NCNN_BUILD="${PROFILED_NCNN_BUILD:-$PROFILED_NCNN_ROOT/build-cpu-profiled}"
PROFILED_RUNNER_BUILD="${PROFILED_RUNNER_BUILD:-$ROOT/build/ncnn_runner_profiled}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

if [[ ! -f "$PROFILED_NCNN_ROOT/src/phyt_profile.cpp" ]]; then
  echo "profiled source is not patched: $PROFILED_NCNN_ROOT" >&2
  exit 2
fi

log_cmd "configure profiled ncnn"
cmake -S "$PROFILED_NCNN_ROOT" -B "$PROFILED_NCNN_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF \
  -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_TESTS=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF

log_cmd "build profiled ncnn static library"
cmake --build "$PROFILED_NCNN_BUILD" --target ncnn --parallel "$JOBS"

log_cmd "build project runners against profiled ncnn"
NCNN_ROOT="$PROFILED_NCNN_ROOT" \
NCNN_BUILD_DIR="$PROFILED_NCNN_BUILD" \
BUILD_DIR="$PROFILED_RUNNER_BUILD" \
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

echo "profiled ncnn build: $PROFILED_NCNN_BUILD"
echo "profiled runner build: $PROFILED_RUNNER_BUILD"

