#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 ABSOLUTE_EMPTY_TARGET_SOURCE_DIR" >&2
  exit 2
fi

TARGET=$1
case "${TARGET}" in
  /*) ;;
  *) echo "target must be absolute" >&2; exit 2 ;;
esac
test ! -e "${TARGET}" || { echo "target already exists: ${TARGET}" >&2; exit 3; }

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ORIGIN=/home/thtf/opt/ncnn_20240410
PARENT_PATCH=/home/thtf/phytium_vision_turbo/results/halo_conv/HC-CV24/final/HC-CV24-RUNTIME-SOURCE-R1.patch
INCREMENTAL_PATCH=${SCRIPT_DIR}/HC-CV26-FINAL-SOURCE-R1.patch
BASE_COMMIT=56775de50990ab7f16627efdcf5529b49541206f

for path in "${ORIGIN}/.git" "${PARENT_PATCH}" "${INCREMENTAL_PATCH}"; do
  test -e "${path}" || { echo "missing ${path}" >&2; exit 2; }
done

git clone --no-hardlinks "${ORIGIN}" "${TARGET}"
git -C "${TARGET}" checkout "${BASE_COMMIT}"
git -C "${TARGET}" apply "${PARENT_PATCH}"
git -C "${TARGET}" apply "${INCREMENTAL_PATCH}"

test "$(git -C "${TARGET}" rev-parse HEAD)" = "${BASE_COMMIT}"
test "$(git -C "${TARGET}" diff --binary | sha256sum | cut -d' ' -f1)" = \
  "$(cat "${SCRIPT_DIR}/cumulative_source_patch.sha256")"

cmake -S "${TARGET}" -B "${TARGET}/build-release" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON \
  -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
  -DNCNN_ARM82FP16FML=ON -DNCNN_INT8=ON -DNCNN_BF16=ON \
  -DNCNN_BENCHMARK=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "${TARGET}/build-release" --target ncnn -- -j8

echo "HC-CV26 source and release libncnn reproduced at ${TARGET}"
