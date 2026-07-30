#!/usr/bin/env bash
set -euo pipefail

# Required: a clean NCNN worktree checked out at the commit recorded in
# BASE_COMMIT.txt and the fixed 100-tensor input file recorded in INPUTS.sha256.
PACKAGE_DIR=$(cd "$(dirname "$0")" && pwd)
: "${NCNN_SRC:?Set NCNN_SRC to a clean writable NCNN worktree}"
: "${INPUTS:?Set INPUTS to ncnn_video_input_tensors.bin}"
OUT_DIR=${OUT_DIR:-${PACKAGE_DIR}/reproduce_run}
BUILD_DIR=${BUILD_DIR:-${NCNN_SRC}/build-cpu-hc-cv24-reproduce}
THREADS=${THREADS:-8}

PATCH=${PACKAGE_DIR}/HC-CV24-RUNTIME-SOURCE-R1.patch
PARENT_PARAM=${PACKAGE_DIR}/halo_core_hc_cv24_parent.ncnn.param
FINAL_PARAM=${PACKAGE_DIR}/halo_core_hc_cv24_final.ncnn.param
MODEL_BIN=${PACKAGE_DIR}/halo_core_hc_cv24_final.ncnn.bin
BENCH_SRC=${PACKAGE_DIR}/ncnn_infer_bench.cpp
STREAM_SRC=${PACKAGE_DIR}/ncnn_batch_output_stream.cpp
EXPECTED_DIGEST_FILE=${PACKAGE_DIR}/BATCH_OUTPUT_EXPECTED.sha256

for path in "${NCNN_SRC}/.git" "${INPUTS}" "${PATCH}" "${PARENT_PARAM}" \
  "${FINAL_PARAM}" "${MODEL_BIN}" "${BENCH_SRC}" "${STREAM_SRC}" \
  "${EXPECTED_DIGEST_FILE}" "${PACKAGE_DIR}/BASE_COMMIT.txt"; do
  test -e "${path}" || { echo "missing required path: ${path}" >&2; exit 2; }
done
test ! -e "${OUT_DIR}" || { echo "OUT_DIR already exists: ${OUT_DIR}" >&2; exit 3; }
mkdir -p "${OUT_DIR}/bin" "${OUT_DIR}/logs"

expected_commit=$(tr -d '[:space:]' < "${PACKAGE_DIR}/BASE_COMMIT.txt")
actual_commit=$(git -C "${NCNN_SRC}" rev-parse HEAD)
if [[ "${actual_commit}" != "${expected_commit}" ]]; then
  echo "NCNN_SRC commit mismatch: expected ${expected_commit}, got ${actual_commit}" >&2
  exit 4
fi

if git -C "${NCNN_SRC}" apply --reverse --check "${PATCH}" >/dev/null 2>&1; then
  echo 'HC-CV24 patch is already applied'
else
  git -C "${NCNN_SRC}" apply --check "${PATCH}"
  git -C "${NCNN_SRC}" apply "${PATCH}"
fi

cmake -S "${NCNN_SRC}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DNCNN_ARM82=ON -DNCNN_INT8=ON \
  -DNCNN_OPENMP=ON -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF \
  > "${OUT_DIR}/logs/cmake.stdout.log" 2> "${OUT_DIR}/logs/cmake.stderr.log"
cmake --build "${BUILD_DIR}" -j8 \
  > "${OUT_DIR}/logs/build.stdout.log" 2> "${OUT_DIR}/logs/build.stderr.log"

compile_runner() {
  local source=$1 output=$2
  /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
    -I"${NCNN_SRC}/src" -I"${BUILD_DIR}/src" "${source}" -o "${output}" \
    "${BUILD_DIR}/src/libncnn.a" -lpthread \
    /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so /usr/lib/aarch64-linux-gnu/libpthread.so
}
compile_runner "${BENCH_SRC}" "${OUT_DIR}/bin/ncnn_infer_bench" \
  > "${OUT_DIR}/logs/bench_build.stdout.log" 2> "${OUT_DIR}/logs/bench_build.stderr.log"
compile_runner "${STREAM_SRC}" "${OUT_DIR}/bin/ncnn_batch_output_stream" \
  > "${OUT_DIR}/logs/stream_build.stdout.log" 2> "${OUT_DIR}/logs/stream_build.stderr.log"

if pgrep -x cc1plus >/dev/null || pgrep -x cmake >/dev/null || pgrep -x make >/dev/null; then
  echo 'unexpected build process remains before measurement' >&2
  exit 5
fi

for route in parent final; do
  if [[ "${route}" == parent ]]; then param=${PARENT_PARAM}; else param=${FINAL_PARAM}; fi
  taskset -c 0-7 "${OUT_DIR}/bin/ncnn_infer_bench" \
    --param "${param}" --bin "${MODEL_BIN}" --input-size 640 --threads "${THREADS}" \
    --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${OUT_DIR}/${route}_benchmark.json" 2> "${OUT_DIR}/logs/${route}_benchmark.stderr.log"
done

taskset -c 0-7 "${OUT_DIR}/bin/ncnn_batch_output_stream" \
  --param "${FINAL_PARAM}" --bin "${MODEL_BIN}" --input-bin "${INPUTS}" \
  --output out0 --input-size 640 --threads "${THREADS}" --packing 1 \
  2> "${OUT_DIR}/logs/final_output_stream.stderr.log" | sha256sum > "${OUT_DIR}/final_outputs.sha256"
expected_digest=$(tr -d '[:space:]' < "${EXPECTED_DIGEST_FILE}")
actual_digest=$(cut -d' ' -f1 "${OUT_DIR}/final_outputs.sha256")
if [[ "${actual_digest}" != "${expected_digest}" ]]; then
  echo "output digest mismatch: expected ${expected_digest}, got ${actual_digest}" >&2
  exit 6
fi

{
  printf 'status=PASS\n'
  printf 'base_commit=%s\n' "${actual_commit}"
  printf 'output_stream_sha256=%s\n' "${actual_digest}"
  sha256sum "${PATCH}" "${PARENT_PARAM}" "${FINAL_PARAM}" "${MODEL_BIN}" \
    "${INPUTS}" "${OUT_DIR}/bin/ncnn_infer_bench" \
    "${OUT_DIR}/bin/ncnn_batch_output_stream" "${OUT_DIR}/parent_benchmark.json" \
    "${OUT_DIR}/final_benchmark.json"
} > "${OUT_DIR}/reproduce_manifest.txt"
echo "HC-CV24 reproduction PASS: ${OUT_DIR}"
