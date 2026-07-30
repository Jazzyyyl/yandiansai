#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV24-repro-audit-r1
BUILD=${SRC}/build-cpu-hc-cv25-layer-profile-r1
OUT=${PROJECT}/results/halo_conv/HC-CV25-CURRENT-FINAL-PROFILE-R1
PARAM=${PROJECT}/results/halo_conv/HC-CV24/final/halo_core_hc_cv24_final.ncnn.param
BIN=${PROJECT}/results/halo_conv/HC-CV24/final/halo_core_hc_cv24_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
RELEASE_BENCH=${PROJECT}/results/halo_conv/HC-CV24/bin/ncnn_infer_bench_hc_cv24
RELEASE_DUMP=${PROJECT}/results/halo_conv/HC-CV24/bin/ncnn_dump_output_hc_cv24
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
STATUS=${OUT}/HC-CV25-R1.status
STARTED_AT=$(date --iso-8601=seconds)

on_exit() {
  code=$?
  mkdir -p "${OUT}"
  {
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

for path in "${SRC}/.git" "${PARAM}" "${BIN}" "${INPUTS}" \
  "${RELEASE_BENCH}" "${RELEASE_DUMP}" "${BENCH_SRC}" "${DUMP_SRC}"; do
  test -e "${path}" || { echo "missing required path: ${path}" >&2; exit 2; }
done
test ! -e "${OUT}" || { echo "immutable output already exists: ${OUT}" >&2; exit 3; }
test ! -e "${BUILD}" || { echo "profile build already exists: ${BUILD}" >&2; exit 3; }
test "$(git -C "${SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
test "$(git -C "${SRC}" diff --binary | sha256sum | cut -d' ' -f1)" = ea4c0f2833a6765f08519b6216957a56f299305c740716385c7d3159733261ce
printf '%s  %s\n' \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/bin" "${OUT}/raw" "${OUT}/logs" "${OUT}/correctness"
ps -eo pid,psr,comm,args --sort=pid > "${OUT}/host_processes_start.txt"
uptime > "${OUT}/host_uptime_start.txt"

cmake -S "${SRC}" -B "${BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON \
  -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
  -DNCNN_ARM82FP16FML=ON -DNCNN_INT8=ON -DNCNN_BF16=ON \
  -DNCNN_BENCHMARK=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  > "${OUT}/logs/cmake.stdout.log" 2> "${OUT}/logs/cmake.stderr.log"
cmake --build "${BUILD}" --target ncnn -- -j8 \
  > "${OUT}/logs/build.stdout.log" 2> "${OUT}/logs/build.stderr.log"

compile_runner() {
  source_file=$1
  output_file=$2
  /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
    -I"${SRC}/src" -I"${BUILD}/src" "${source_file}" -o "${output_file}" \
    "${BUILD}/src/libncnn.a" -lpthread \
    /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
    /usr/lib/aarch64-linux-gnu/libpthread.so
}

compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv25_profile" \
  > "${OUT}/logs/bench_build.stdout.log" 2> "${OUT}/logs/bench_build.stderr.log"
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv25_profile" \
  > "${OUT}/logs/dump_build.stdout.log" 2> "${OUT}/logs/dump_build.stderr.log"

taskset -c 0-7 "${RELEASE_DUMP}" \
  --param "${PARAM}" --bin "${BIN}" --output out0 --input-size 640 \
  --threads 8 --packing 1 --precision default --fill 0.01337 \
  --out-bin "${OUT}/correctness/release.bin" \
  --out-json "${OUT}/correctness/release.json" \
  > "${OUT}/logs/release_correctness.stdout.log" \
  2> "${OUT}/logs/release_correctness.stderr.log"
taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv25_profile" \
  --param "${PARAM}" --bin "${BIN}" --output out0 --input-size 640 \
  --threads 8 --packing 1 --precision default --fill 0.01337 \
  --out-bin "${OUT}/correctness/profile.bin" \
  --out-json "${OUT}/correctness/profile.json" \
  > "${OUT}/logs/profile_correctness.stdout.log" \
  2> "${OUT}/logs/profile_correctness.stderr.log"
cmp "${OUT}/correctness/release.bin" "${OUT}/correctness/profile.bin"

for rep in 1 2 3; do
  taskset -c 0-7 "${RELEASE_BENCH}" \
    --param "${PARAM}" --bin "${BIN}" --input-size 640 --threads 8 \
    --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${OUT}/raw/release_rep${rep}.json" \
    2> "${OUT}/logs/release_rep${rep}.stderr.log"
  sleep 2
done

taskset -c 0-7 "${OUT}/bin/ncnn_infer_bench_hc_cv25_profile" \
  --param "${PARAM}" --bin "${BIN}" --input-size 640 --threads 8 \
  --packing 1 --warmup 0 --runs 3 --input-bin "${INPUTS}" \
  > "${OUT}/raw/layer_bench.json" \
  2> "${OUT}/raw/layer_profile.log"

{
  printf 'experiment_id=HC-CV25-CURRENT-FINAL-PROFILE-R1\n'
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'source_base_commit=56775de50990ab7f16627efdcf5529b49541206f\n'
  printf 'source_patch_sha256=ea4c0f2833a6765f08519b6216957a56f299305c740716385c7d3159733261ce\n'
  printf 'selected_graph=a0_b1_c1\n'
  printf 'protocol=fixed100,threads8,affinity0-7,warmup10_release,warmup0_profile,3_process_controls,300_profile_frames\n'
  sha256sum "${PARAM}" "${BIN}" "${INPUTS}" "${RELEASE_BENCH}" \
    "${OUT}/bin/ncnn_infer_bench_hc_cv25_profile" \
    "${OUT}/correctness/release.bin" "${OUT}/correctness/profile.bin"
} > "${OUT}/HC-CV25-MANIFEST-R1.txt"
find "${OUT}" -type f ! -name sha256sum.txt -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
echo 'HC-CV25 current-final layer profile completed'
