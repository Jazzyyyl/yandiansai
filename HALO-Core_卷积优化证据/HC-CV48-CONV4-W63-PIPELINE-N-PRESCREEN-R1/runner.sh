#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV48-CONV4-W63-PIPELINE-N-PRESCREEN-R1
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV48
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV48-conv4-w63-pipeline-n-r1
BUILD=${SRC}/build-release-hc-cv48-smoke-r1
BIN_DIR=${SRC}/dev-bin
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
BENCH=${BIN_DIR}/ncnn_infer_bench_hc_cv48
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

test ! -e "${OUT}" || exit 3
for path in "${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${BENCH}" "${BATCH_SRC}" \
  "${BUILD}/src/libncnn.a" "${STAGE}/prescreen_protocol_r1.json" \
  "${STAGE}/analyze_hc_cv48_prescreen_r1.py" \
  "${STAGE}/HC-CV48-CONV4-W63-PIPELINE-N-PRESCREEN-R1.sh"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done

mkdir -p "${OUT}/bin" "${OUT}/correctness" "${OUT}/logs" "${OUT}/raw" \
  "${OUT}/diagnostic" "${OUT}/source_snapshot"
cp "${STAGE}/prescreen_protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv48_prescreen_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV48-CONV4-W63-PIPELINE-N-PRESCREEN-R1.sh" "${OUT}/runner.sh"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" \
  "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp" "${OUT}/source_snapshot/"
cp /tmp/hc_cv48_build.out /tmp/hc_cv48_build.err /tmp/hc_cv48_cmake.out \
  /tmp/hc_cv48_cmake.err "${OUT}/logs/" 2>/dev/null || true
for f in /tmp/hc_cv48_c0_profile.json /tmp/hc_cv48_c1_profile.json \
  /tmp/hc_cv48_c2_profile.json /tmp/hc_cv48_profile_compare.json \
  /tmp/hc_cv48_c0_profile.log /tmp/hc_cv48_c1_profile.log /tmp/hc_cv48_c2_profile.log; do
  test -f "${f}" && cp "${f}" "${OUT}/diagnostic/"
done
cp -a /tmp/hc_cv48_smoke "${OUT}/diagnostic/constant_smoke"

/usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
  -I"${SRC}/src" -I"${BUILD}/src" "${BATCH_SRC}" \
  -o "${OUT}/bin/ncnn_batch_output_stream_hc_cv48" "${BUILD}/src/libncnn.a" \
  -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
  /usr/lib/aarch64-linux-gnu/libpthread.so \
  > "${OUT}/logs/batch_build.stdout.log" 2> "${OUT}/logs/batch_build.stderr.log"

common_env=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  HC_CV46_CONV4_TILE_N=92 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE)

stream_hash() {
  local route=$1 output=$2 pipeline=0
  [[ "${route}" = c2 ]] && pipeline=1
  env "${common_env[@]}" HC_CV48_CONV4_PIPELINE_N="${pipeline}" \
    timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_batch_output_stream_hc_cv48" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --input-bin "${INPUTS}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 \
    2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
}
for output in 11 12 out0; do
  stream_hash c1 "${output}" > "${OUT}/correctness/${output}_c1.sha256"
  stream_hash c2 "${output}" > "${OUT}/correctness/${output}_c2.sha256"
  cmp "${OUT}/correctness/${output}_c1.sha256" "${OUT}/correctness/${output}_c2.sha256"
done
printf 'c1_c2_all_three_fixed100_output_streams_byte_identical\n' > "${OUT}/correctness/PASS.txt"

run_route() {
  local route=$1 destination=$2 pipeline=0
  [[ "${route}" = c2 ]] && pipeline=1
  env "${common_env[@]}" HC_CV48_CONV4_PIPELINE_N="${pipeline}" \
    timeout 300 taskset -c 0-7 "${BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${destination}" 2> "${destination%.json}.stderr.log"
}

printf 'pair,order,temp_before_c,temp_after_c\n' > "${OUT}/pair_index.csv"
for pair in 1 2 3 4 5; do
  if (( pair % 2 == 1 )); then order='c1 c2'; else order='c2 c1'; fi
  pair_dir=$(printf '%s/raw/pair%02d' "${OUT}" "${pair}")
  mkdir -p "${pair_dir}"
  temp_before=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  seq=0
  for route in ${order}; do
    seq=$((seq + 1))
    run_route "${route}" "${pair_dir}/seq${seq}_${route}.json"
    sleep 1
  done
  temp_after=$(awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp)
  printf '%s,%s,%s,%s\n' "${pair}" "${order// /-}" "${temp_before}" "${temp_after}" >> "${OUT}/pair_index.csv"
  sleep 2
done

decision=$(python3 "${STAGE}/analyze_hc_cv48_prescreen_r1.py" --out-dir "${OUT}")
{
  printf '# HC-CV48 exploratory pre-screen\n\n'
  printf 'Decision: `%s`\n\n' "${decision}"
  printf 'This result is elimination-only and is not a deployable speed claim. '
  printf 'HC-CV47 remains DROP. The layer-profile files are diagnostic cross-run observations only.\n'
} > "${OUT}/README.md"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'source_header_sha256='; sha256sum "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1
  printf 'benchmark_sha256='; sha256sum "${BENCH}" | cut -d' ' -f1
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
