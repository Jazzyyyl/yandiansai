#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV51
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV51-conv4-w63-micropack12-alloc-r1
BASE_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV50-conv4-w63-micropack12-r1
BUILD=${SRC}/build-release-hc-cv51-r1
PARENT=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
P_BENCH=${PARENT}/final/ncnn_infer_bench_hc_cv44
C_BENCH=${SRC}/dev-bin/ncnn_infer_bench_hc_cv51
C_DUMP=${SRC}/dev-bin/ncnn_dump_output_hc_cv51
C_BATCH=${SRC}/dev-bin/ncnn_batch_output_stream_hc_cv51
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

test ! -e "${OUT}" || exit 3
for path in "${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${P_BENCH}" "${C_BENCH}" \
  "${C_DUMP}" "${C_BATCH}" "${BUILD}/src/libncnn.a" \
  "${STAGE}/protocol_r1.json" "${STAGE}/analyze_hc_cv51_r1.py" \
  "${STAGE}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1.sh"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done

mkdir -p "${OUT}/correctness/synthetic" "${OUT}/correctness/fixed100" \
  "${OUT}/phase" "${OUT}/raw" "${OUT}/logs" "${OUT}/source_snapshot"
cp "${STAGE}/protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv51_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1.sh" "${OUT}/runner.sh"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" \
  "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp" "${OUT}/source_snapshot/"
cp /tmp/hc_cv51_cmake.out /tmp/hc_cv51_cmake.err /tmp/hc_cv51_build.out \
  /tmp/hc_cv51_build.err "${OUT}/logs/"
diff -u "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" \
  "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" \
  > "${OUT}/HC-CV51-INCREMENTAL-SOURCE-R1.patch" || true
(cd "${SRC}" && git diff -- src/layer/arm/convolution_3x3_winograd_fp16s.h \
  src/layer/arm/convolution_arm_asimdhp.cpp) > "${OUT}/HC-CV51-CUMULATIVE-SOURCE-R1.patch"

common_env=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=FALSE)

dump_hash() {
  local route=$1 output=$2 fill=$3 name=$4 alloc=0
  [[ "${route}" = c3 ]] && alloc=1
  local bin_path="${OUT}/correctness/synthetic/${name}_${output}_${route}.bin"
  if [[ "${alloc}" = 1 ]]; then
    env "${common_env[@]}" HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 \
      HC_CV51_CONV4_ALLOC_PRESERVE=1 \
      timeout 120 taskset -c 0-7 "${C_DUMP}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input in0 --output "${output}" --input-size 640 --threads 8 --packing 1 \
      --precision default --fill "${fill}" --out-bin "${bin_path}" \
      --out-json "${OUT}/correctness/synthetic/${name}_${output}_${route}.json" \
      >/dev/null 2> "${OUT}/logs/${name}_${output}_${route}.stderr.log"
  else
    env -u HC_CV50_CONV4_MICRO_PACK -u HC_CV51_CONV4_ALLOC_PRESERVE \
      "${common_env[@]}" HC_CV46_CONV4_TILE_N=92 \
      timeout 120 taskset -c 0-7 "${C_DUMP}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input in0 --output "${output}" --input-size 640 --threads 8 --packing 1 \
      --precision default --fill "${fill}" --out-bin "${bin_path}" \
      --out-json "${OUT}/correctness/synthetic/${name}_${output}_${route}.json" \
      >/dev/null 2> "${OUT}/logs/${name}_${output}_${route}.stderr.log"
  fi
  sha256sum "${bin_path}" | cut -d' ' -f1 > "${bin_path%.bin}.sha256"
}

fills=('zero:0' 'one:1' 'minus_one:-1' 'quarter:0.25' 'minus_quarter:-0.25' 'probe:0.01337' 'large:3.5')
for item in "${fills[@]}"; do
  name=${item%%:*}; fill=${item#*:}
  for output in 11 12 out0; do
    dump_hash c1 "${output}" "${fill}" "${name}"
    dump_hash c3 "${output}" "${fill}" "${name}"
    cmp "${OUT}/correctness/synthetic/${name}_${output}_c1.sha256" \
      "${OUT}/correctness/synthetic/${name}_${output}_c3.sha256"
  done
done

stream_hash() {
  local route=$1 output=$2 alloc=0
  [[ "${route}" = c3 ]] && alloc=1
  if [[ "${alloc}" = 1 ]]; then
    env "${common_env[@]}" HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 \
      HC_CV51_CONV4_ALLOC_PRESERVE=1 \
      timeout 300 taskset -c 0-7 "${C_BATCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
      2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
  else
    env -u HC_CV50_CONV4_MICRO_PACK -u HC_CV51_CONV4_ALLOC_PRESERVE \
      "${common_env[@]}" HC_CV46_CONV4_TILE_N=92 \
      timeout 300 taskset -c 0-7 "${C_BATCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
      2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
  fi
}
for output in 11 12 out0; do
  stream_hash c1 "${output}" > "${OUT}/correctness/fixed100/${output}_c1.sha256"
  stream_hash c3 "${output}" > "${OUT}/correctness/fixed100/${output}_c3.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_c1.sha256" \
    "${OUT}/correctness/fixed100/${output}_c3.sha256"
done
printf 'seven_fills_and_fixed100_all_three_outputs_c1_c3_byte_identical\n' > "${OUT}/correctness/PASS.txt"

run_candidate() {
  local tile=$1 alloc=$2 destination=$3 phase=${4:-0}
  if [[ "${alloc}" = 1 && "${phase}" = 1 ]]; then
    env "${common_env[@]}" HC_CV46_CONV4_TILE_N="${tile}" \
      HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1 HC_CV46_PHASE_TRACE=1 \
      timeout 300 taskset -c 0-7 "${C_BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  elif [[ "${alloc}" = 1 ]]; then
    env -u HC_CV46_PHASE_TRACE "${common_env[@]}" HC_CV46_CONV4_TILE_N="${tile}" \
      HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1 \
      timeout 300 taskset -c 0-7 "${C_BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  elif [[ "${phase}" = 1 ]]; then
    env -u HC_CV50_CONV4_MICRO_PACK -u HC_CV51_CONV4_ALLOC_PRESERVE \
      "${common_env[@]}" HC_CV46_CONV4_TILE_N="${tile}" \
      HC_CV46_PHASE_TRACE=1 \
      timeout 300 taskset -c 0-7 "${C_BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  else
    env -u HC_CV50_CONV4_MICRO_PACK -u HC_CV51_CONV4_ALLOC_PRESERVE \
      -u HC_CV46_PHASE_TRACE "${common_env[@]}" \
      HC_CV46_CONV4_TILE_N="${tile}" \
      timeout 300 taskset -c 0-7 "${C_BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  fi
}
run_candidate 92 0 "${OUT}/phase/c1.json" 1
run_candidate 92 1 "${OUT}/phase/c3.json" 1

run_route() {
  local route=$1 destination=$2
  case "${route}" in
    parent)
      env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
        OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=FALSE \
        timeout 300 taskset -c 0-7 "${P_BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
        --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
        > "${destination}" 2> "${destination%.json}.stderr.log" ;;
    c0) run_candidate 0 0 "${destination}" 0 ;;
    c1) run_candidate 92 0 "${destination}" 0 ;;
    c3) run_candidate 92 1 "${destination}" 0 ;;
  esac
}

orders=(
  'parent c0 c1 c3'
  'c3 c1 c0 parent'
  'c0 c3 parent c1'
  'c1 parent c3 c0'
  'parent c1 c0 c3'
)
printf 'block,order,temp_before_c,temp_after_c\n' > "${OUT}/block_index.csv"
for index in 0 1 2 3 4; do
  block=$((index + 1))
  directory=$(printf '%s/raw/block%02d' "${OUT}" "${block}")
  mkdir -p "${directory}"
  temp_before=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  seq=0
  for route in ${orders[$index]}; do
    seq=$((seq + 1))
    run_route "${route}" "${directory}/seq${seq}_${route}.json"
    sleep 1
  done
  temp_after=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  printf '%s,%s,%s,%s\n' "${block}" "${orders[$index]// /-}" "${temp_before}" "${temp_after}" >> "${OUT}/block_index.csv"
  sleep 2
done

decision=$(python3 "${STAGE}/analyze_hc_cv51_r1.py" --out-dir "${OUT}")
{
  printf '# HC-CV51 Winograd F63 allocation-preserved micro-pack12 development screen\n\n'
  printf 'Decision: `%s`\n\n' "${decision}"
  printf 'This is a development screen. Even SELECT requires a separate nine-restart formal gate.\n'
} > "${OUT}/README.md"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'source_header_sha256='; sha256sum "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1
  printf 'benchmark_sha256='; sha256sum "${C_BENCH}" | cut -d' ' -f1
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
