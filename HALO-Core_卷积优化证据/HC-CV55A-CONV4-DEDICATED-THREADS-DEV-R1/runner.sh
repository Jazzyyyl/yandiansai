#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV55A-CONV4-DEDICATED-THREADS-DEV-R1
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV55A
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
BASE_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV54-conv4-single-omp-team-r1
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV55A-conv4-dedicated-threads-r1
BUILD=${SRC}/build-release-hc-cv55a-r1
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
HC44=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1
HC54=${PROJECT}/results/halo_conv/HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
P_BENCH=${HC44}/final/ncnn_infer_bench_hc_cv44
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
STATUS=${OUT}/${RUN_ID}.status
STARTED_AT=$(date --iso-8601=seconds)

on_exit() {
  code=$?
  mkdir -p "${OUT}"
  printf 'exit_code=%s\nstarted_at=%s\nfinished_at=%s\n' "${code}" "${STARTED_AT}" "$(date --iso-8601=seconds)" > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

for p in "${BASE_SRC}/.git" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${P_BENCH}" "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" \
  "${STAGE}/apply_hc_cv55a.py" "${STAGE}/analyze_hc_cv55a_r1.py" "${STAGE}/protocol_r1.json"; do test -e "${p}" || exit 2; done
grep -qx DROP_HC54_SINGLE_TEAM_DEV "${HC54}/decision.txt"
test ! -e "${OUT}" && test ! -e "${SRC}"

mkdir -p "${OUT}"/{bin,correctness/synthetic,correctness/fixed100,logs,raw,phase,trace,source_snapshot}
cp "${STAGE}/protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/apply_hc_cv55a.py" "${STAGE}/analyze_hc_cv55a_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV55A-CONV4-DEDICATED-THREADS-DEV-R1.sh" "${OUT}/runner.sh"
mkdir -p "${SRC}"
tar -C "${BASE_SRC}" --exclude='./build-*' --exclude='./dev-bin' -cf - . | tar -C "${SRC}" -xf -
python3 "${STAGE}/apply_hc_cv55a.py" "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h"
cp "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/parent_header.h"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/candidate_header.h"
diff -u "${OUT}/source_snapshot/parent_header.h" "${OUT}/source_snapshot/candidate_header.h" > "${OUT}/HC-CV55A-INCREMENTAL-SOURCE-R1.patch" || true
python3 - "${OUT}/source_snapshot/candidate_header.h" "${OUT}/source_audit.json" <<'PY'
import json, pathlib, sys
s=pathlib.Path(sys.argv[1]).read_text()
checks={
 'exact_shape_guard_retained':'M == 8 && N == 729 && K == 16 && outw == 160 && outh == 160' in s,
 'thread_env_once':s.count('HC_CV55_CONV4_THREADS') == 1,
 'allowed_threads_exact':all(x in s for x in ('requested == 4','requested == 6','requested == 8')),
 'physical_allocation_uses_nT':'Mat B_microX(TILE_N * B * TILE_K, 1, nT' in s and 'hc_cv54_top_tileX.create(TILE_N * B * TILE_M, 1, nT' in s,
 'parallel_uses_dedicated_count':'#pragma omp parallel num_threads(hc_cv55_team_threads)' in s,
 'logical_tasks_unchanged':'ppjk < nn_NK' in s and 'ppij < nn_M * nn_N' in s,
}
assert all(checks.values()), checks
pathlib.Path(sys.argv[2]).write_text(json.dumps(checks,indent=2)+'\n')
PY

{ date --iso-8601=seconds; uname -a; lscpu; uptime; free -h; ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -80; } > "${OUT}/host_preflight.txt"
cmake -S "${SRC}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON \
  -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON -DNCNN_ARM82FP16FML=ON \
  -DNCNN_INT8=ON -DNCNN_BF16=ON -DNCNN_BENCHMARK=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  > "${OUT}/logs/cmake.stdout.log" 2> "${OUT}/logs/cmake.stderr.log"
cmake --build "${BUILD}" --target ncnn -- -j8 > "${OUT}/logs/build.stdout.log" 2> "${OUT}/logs/build.stderr.log"

compile_runner() {
  /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 -I"${SRC}/src" -I"${BUILD}/src" "$1" -o "$2" \
    "${BUILD}/src/libncnn.a" -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so /usr/lib/aarch64-linux-gnu/libpthread.so \
    > "${OUT}/logs/$3.stdout.log" 2> "${OUT}/logs/$3.stderr.log"
}
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv55a" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv55a" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv55a" batch_build

base_env=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_PROC_BIND=FALSE)
candidate_env=(HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1)
run_env() {
  local route=$1; shift
  case "${route}" in
    parent) env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT "${base_env[@]}" "$@" ;;
    c3) env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT -u HC_CV54_CONV4_SINGLE_TEAM -u HC_CV55_CONV4_THREADS "${base_env[@]}" "${candidate_env[@]}" "$@" ;;
    t8|t6|t4) env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT "${base_env[@]}" "${candidate_env[@]}" HC_CV54_CONV4_SINGLE_TEAM=1 HC_CV55_CONV4_THREADS="${route#t}" "$@" ;;
  esac
}

fills=('zero:0' 'one:1' 'minus_one:-1' 'quarter:0.25' 'minus_quarter:-0.25' 'probe:0.01337' 'large:3.5')
for item in "${fills[@]}"; do
  name=${item%%:*}; fill=${item#*:}
  for output in 11 12 out0; do
    for route in c3 t8 t6 t4; do
      bin=${OUT}/correctness/synthetic/${name}_${output}_${route}.bin
      run_env "${route}" timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv55a" --param "${PARAM}" --bin "${MODEL_BIN}" \
        --input in0 --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default --fill "${fill}" \
        --out-bin "${bin}" --out-json "${bin%.bin}.json" >/dev/null 2> "${OUT}/logs/${name}_${output}_${route}.stderr.log"
    done
    cmp "${OUT}/correctness/synthetic/${name}_${output}_c3.bin" "${OUT}/correctness/synthetic/${name}_${output}_t8.bin"
    cmp "${OUT}/correctness/synthetic/${name}_${output}_c3.bin" "${OUT}/correctness/synthetic/${name}_${output}_t6.bin"
    cmp "${OUT}/correctness/synthetic/${name}_${output}_c3.bin" "${OUT}/correctness/synthetic/${name}_${output}_t4.bin"
  done
done
for output in 11 12 out0; do
  for route in c3 t8 t6 t4; do
    run_env "${route}" timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_batch_output_stream_hc_cv55a" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" \
      | sha256sum | cut -d' ' -f1 > "${OUT}/correctness/fixed100/${output}_${route}.sha256"
  done
  cmp "${OUT}/correctness/fixed100/${output}_c3.sha256" "${OUT}/correctness/fixed100/${output}_t8.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_c3.sha256" "${OUT}/correctness/fixed100/${output}_t6.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_c3.sha256" "${OUT}/correctness/fixed100/${output}_t4.sha256"
done
printf 'c3_t8_t6_t4_byte_exact_all_fills_and_fixed100_outputs\n' > "${OUT}/correctness/PASS.txt"

for route in t8 t6 t4; do
  run_env "${route}" HC_CV54_TRACE=1 timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv55a" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input in0 --output out0 --input-size 640 --threads 8 --packing 1 --precision default --fill 0.01337 \
    --out-bin "${OUT}/trace/${route}.bin" --out-json "${OUT}/trace/${route}.json" >/dev/null 2> "${OUT}/trace/${route}.stderr.log"
done

run_bench() {
  local route=$1 destination=$2 phase=${3:-0}; local binary=${OUT}/bin/ncnn_infer_bench_hc_cv55a; [[ "${route}" = parent ]] && binary=${P_BENCH}
  local extra=(); [[ "${phase}" = 1 ]] && extra=(HC_CV46_PHASE_TRACE=1)
  run_env "${route}" "${extra[@]}" timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" > "${destination}" 2> "${destination%.json}.stderr.log"
}
for route in c3 t8 t6 t4; do run_bench "${route}" "${OUT}/phase/${route}.json" 1; done

orders=('parent c3 t8 t6 t4' 't4 t6 t8 c3 parent' 'c3 t6 parent t4 t8' 't6 t8 t4 parent c3' 't8 parent c3 t4 t6')
printf 'block,order,temp_before_c,temp_after_c\n' > "${OUT}/block_index.csv"
for index in 0 1 2 3 4; do
  block=$((index+1)); dir=$(printf '%s/raw/block%02d' "${OUT}" "${block}"); mkdir -p "${dir}"
  before=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp); seq=0
  for route in ${orders[$index]}; do seq=$((seq+1)); run_bench "${route}" "${dir}/seq${seq}_${route}.json" 0; sleep 1; done
  after=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  printf '%s,%s,%s,%s\n' "${block}" "${orders[$index]// /-}" "${before}" "${after}" >> "${OUT}/block_index.csv"; sleep 2
done

decision=$(python3 "${STAGE}/analyze_hc_cv55a_r1.py" --out-dir "${OUT}")
printf '# HC55A dedicated conv4 thread screen\n\nDecision: `%s`\n' "${decision}" > "${OUT}/README.md"
{
 printf 'experiment_id=%s\ndecision=%s\n' "${RUN_ID}" "${decision}"
 printf 'source_header_sha256='; sha256sum "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1
 printf 'benchmark_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv55a" | cut -d' ' -f1
 printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
[[ "${decision}" = SELECT_HC55A_*_FOR_SLOVENSKA600 ]]
