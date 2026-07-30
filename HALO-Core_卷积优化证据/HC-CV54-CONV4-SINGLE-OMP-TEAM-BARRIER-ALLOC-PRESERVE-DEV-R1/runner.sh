#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV54
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
BASE_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV51-conv4-w63-micropack12-alloc-r1
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV54-conv4-single-omp-team-r1
BUILD=${SRC}/build-release-hc-cv54-r1
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
STATUS=${OUT}/${RUN_ID}.status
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

for path in "${BASE_SRC}/.git" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" \
  "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" "${STAGE}/apply_hc_cv54.py" \
  "${STAGE}/analyze_hc_cv54_dev_r1.py" "${STAGE}/protocol_r1.json" \
  "${STAGE}/HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1.sh"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
test ! -e "${OUT}" || exit 3
test ! -e "${SRC}" || exit 3
test "$(git -C "${BASE_SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
python3 "${STAGE}/apply_hc_cv54.py" --check "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h"

mkdir -p "${OUT}/bin" "${OUT}/correctness/synthetic" "${OUT}/correctness/fixed100" \
  "${OUT}/logs" "${OUT}/raw" "${OUT}/phase" "${OUT}/trace" "${OUT}/source_snapshot"
cp "${STAGE}/protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/apply_hc_cv54.py" "${STAGE}/analyze_hc_cv54_dev_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1.sh" "${OUT}/runner.sh"

mkdir -p "${SRC}"
tar -C "${BASE_SRC}" --exclude='./build-*' --exclude='./dev-bin' -cf - . | tar -C "${SRC}" -xf -
python3 "${STAGE}/apply_hc_cv54.py" "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h"
python3 "${STAGE}/apply_hc_cv54.py" --check "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" > "${OUT}/logs/patch_check.log"

cp "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/parent_convolution_3x3_winograd_fp16s.h"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/convolution_3x3_winograd_fp16s.h"
diff -u "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" \
  "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" > "${OUT}/HC-CV54-INCREMENTAL-SOURCE-R1.patch" || true

python3 - "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_audit.json" <<'PY'
import json, pathlib, sys
s = pathlib.Path(sys.argv[1]).read_text()
single = s.index('#pragma omp parallel num_threads(nT) shared(B_microX')
first = s.index('#pragma omp for schedule(static)', single)
release = s.index('B_microX.release();', first)
create = s.index('hc_cv54_top_tileX.create(', release)
second = s.index('#pragma omp for schedule(static)', create)
checks = {
    'exact_shape_guard_retained': 'M == 8 && N == 729 && K == 16 && outw == 160 && outh == 160' in s,
    'single_new_env_guard': s.count('HC_CV54_CONV4_SINGLE_TEAM') == 1,
    'single_team_region': s.count('#pragma omp parallel num_threads(nT) shared(B_microX') == 1,
    'two_static_worksharing_loops_in_order': single < first < release < create < second,
    'release_before_top_create': release < create,
    'explicit_interstage_barrier': '#pragma omp barrier' in s[create:second],
    'legacy_c3_branch_retained': 'if (!hc_cv54_single_team)' in s,
    'task_map_trace_present': s.count('HC_CV54_TASK_MAP') == 1,
    'arithmetic_kernel_call_retained': 'conv3x3s1_winograd_gemm_transB_packed_tile_fp16sa' in s[single:second + 4000],
}
assert all(checks.values()), checks
pathlib.Path(sys.argv[2]).write_text(json.dumps(checks, indent=2) + '\n')
PY

{
  date --iso-8601=seconds
  uname -a
  lscpu
  /usr/bin/c++ --version
  cmake --version
  uptime
  free -h
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80
} > "${OUT}/host_preflight.txt"

cmake -S "${SRC}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON \
  -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
  -DNCNN_ARM82FP16FML=ON -DNCNN_INT8=ON -DNCNN_BF16=ON \
  -DNCNN_BENCHMARK=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  > "${OUT}/logs/cmake.stdout.log" 2> "${OUT}/logs/cmake.stderr.log"
cmake --build "${BUILD}" --target ncnn -- -j8 \
  > "${OUT}/logs/build.stdout.log" 2> "${OUT}/logs/build.stderr.log"
cp "${BUILD}/compile_commands.json" "${OUT}/compile_commands.json"

compile_runner() {
  local source_file=$1 output_file=$2 tag=$3
  /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
    -I"${SRC}/src" -I"${BUILD}/src" "${source_file}" -o "${output_file}" \
    "${BUILD}/src/libncnn.a" -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
    /usr/lib/aarch64-linux-gnu/libpthread.so \
    > "${OUT}/logs/${tag}.stdout.log" 2> "${OUT}/logs/${tag}.stderr.log"
}
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv54" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv54" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv54" batch_build

common_env=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1 \
  OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_PROC_BIND=FALSE)

run_env() {
  local route=$1
  shift
  if [[ "${route}" = hc54 ]]; then
    env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT "${common_env[@]}" HC_CV54_CONV4_SINGLE_TEAM=1 "$@"
  else
    env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT -u HC_CV54_CONV4_SINGLE_TEAM -u HC_CV54_TRACE "${common_env[@]}" "$@"
  fi
}

dump_hash() {
  local route=$1 output=$2 fill=$3 name=$4
  local bin_path=${OUT}/correctness/synthetic/${name}_${output}_${route}.bin
  run_env "${route}" timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv54" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --input in0 --output "${output}" \
    --input-size 640 --threads 8 --packing 1 --precision default --fill "${fill}" \
    --out-bin "${bin_path}" --out-json "${OUT}/correctness/synthetic/${name}_${output}_${route}.json" \
    >/dev/null 2> "${OUT}/logs/${name}_${output}_${route}.stderr.log"
  sha256sum "${bin_path}" | cut -d' ' -f1 > "${bin_path%.bin}.sha256"
}

fills=('zero:0' 'one:1' 'minus_one:-1' 'quarter:0.25' 'minus_quarter:-0.25' 'probe:0.01337' 'large:3.5')
for item in "${fills[@]}"; do
  name=${item%%:*}; fill=${item#*:}
  for output in 11 12 out0; do
    dump_hash c3 "${output}" "${fill}" "${name}"
    dump_hash hc54 "${output}" "${fill}" "${name}"
    cmp "${OUT}/correctness/synthetic/${name}_${output}_c3.bin" \
      "${OUT}/correctness/synthetic/${name}_${output}_hc54.bin"
  done
done

stream_hash() {
  local route=$1 output=$2
  run_env "${route}" timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_batch_output_stream_hc_cv54" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --input-bin "${INPUTS}" --output "${output}" \
    --input-size 640 --threads 8 --packing 1 2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" \
    | sha256sum | cut -d' ' -f1
}
for output in 11 12 out0; do
  stream_hash c3 "${output}" > "${OUT}/correctness/fixed100/${output}_c3.sha256"
  stream_hash hc54 "${output}" > "${OUT}/correctness/fixed100/${output}_hc54.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_c3.sha256" \
    "${OUT}/correctness/fixed100/${output}_hc54.sha256"
done
printf 'seven_fills_and_fixed100_all_three_outputs_c3_hc54_byte_identical\n' > "${OUT}/correctness/PASS.txt"

env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT "${common_env[@]}" HC_CV54_CONV4_SINGLE_TEAM=1 HC_CV54_TRACE=1 \
  timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv54" --param "${PARAM}" \
  --bin "${MODEL_BIN}" --input in0 --output out0 --input-size 640 --threads 8 --packing 1 \
  --precision default --fill 0.01337 --out-bin "${OUT}/trace/hc54.bin" \
  --out-json "${OUT}/trace/hc54.json" >/dev/null 2> "${OUT}/trace/hc54.stderr.log"

run_bench() {
  local route=$1 destination=$2 phase=${3:-0}
  local phase_env=()
  [[ "${phase}" = 1 ]] && phase_env=(HC_CV46_PHASE_TRACE=1)
  run_env "${route}" "${phase_env[@]}" timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_infer_bench_hc_cv54" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --input-size 640 --threads 8 --packing 1 \
    --warmup 10 --runs 1 --input-bin "${INPUTS}" > "${destination}" 2> "${destination%.json}.stderr.log"
}
run_bench c3 "${OUT}/phase/c3.json" 1
run_bench hc54 "${OUT}/phase/hc54.json" 1

orders=('c3 hc54' 'hc54 c3' 'c3 hc54' 'hc54 c3' 'c3 hc54')
printf 'block,order,temp_before_c,temp_after_c\n' > "${OUT}/block_index.csv"
for index in 0 1 2 3 4; do
  block=$((index + 1))
  directory=$(printf '%s/raw/block%02d' "${OUT}" "${block}")
  mkdir -p "${directory}"
  temp_before=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  seq=0
  for route in ${orders[$index]}; do
    seq=$((seq + 1))
    run_bench "${route}" "${directory}/seq${seq}_${route}.json" 0
    sleep 1
  done
  temp_after=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  printf '%s,%s,%s,%s\n' "${block}" "${orders[$index]// /-}" "${temp_before}" "${temp_after}" >> "${OUT}/block_index.csv"
  sleep 2
done

decision=$(python3 "${STAGE}/analyze_hc_cv54_dev_r1.py" --out-dir "${OUT}")
{
  printf '# HC54 conv4 single OpenMP team development gate\n\n'
  printf 'Decision: `%s`\n\n' "${decision}"
  printf 'C3 and HC54 use the same binary and default libgomp wait policy. This is not deployable without all subsequent gates.\n'
} > "${OUT}/README.md"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'base_source_header_sha256='; sha256sum "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1
  printf 'candidate_source_header_sha256='; sha256sum "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1
  printf 'benchmark_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv54" | cut -d' ' -f1
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
[[ "${decision}" = SELECT_HC54_FOR_SLOVENSKA600 ]]
