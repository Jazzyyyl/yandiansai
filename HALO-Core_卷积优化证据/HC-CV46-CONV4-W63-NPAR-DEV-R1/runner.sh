#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV46
RUN_ID=HC-CV46-CONV4-W63-NPAR-DEV-R1
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV46-conv4-winograd63-nsplit-r1
BUILD=${SRC}/build-release-hc-cv46-screen-r1
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
HC44_FORMAL=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1
HC44_VIDEO=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3
HC44_PROFILE=${PROJECT}/results/halo_conv/HC-CV44-POST-VIDEO-PROFILE-R2
HC45=${PROJECT}/results/halo_conv/HC-CV45-CONV4-ROW-TILE-H20-DEV-R2
PARENT_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1
PARENT_BUILD=${PARENT_SRC}/build-release-hc-cv44-dev-r1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
PARENT_BENCH=${HC44_FORMAL}/final/ncnn_infer_bench_hc_cv44
PARENT_DUMP=${HC44_FORMAL}/final/ncnn_dump_output_hc_cv44
PARENT_BATCH=${HC44_FORMAL}/final/ncnn_batch_output_stream_hc_cv44
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
PATTERN_SRC=${PROJECT}/scripts/conv_optimization/HC-CV45/ncnn_dump_pattern.cpp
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

required=("${SRC}/.git" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" \
  "${PARENT_BENCH}" "${PARENT_DUMP}" "${PARENT_BATCH}" \
  "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" "${PATTERN_SRC}" \
  "${STAGE}/protocol_r1.json" "${STAGE}/analyze_hc_cv46_screen_r1.py" \
  "${STAGE}/HC-CV46-CONV4-W63-NPAR-DEV-R1.sh")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx KEEP_VIDEO_CONV2_SHAPE_FIRST "${HC44_VIDEO}/decision.txt"
grep -qx 'exit_code=0' "${HC44_PROFILE}/HC-CV44-POST-VIDEO-PROFILE-R2.status"
grep -qx 'exit_code=1' "${HC45}/HC-CV45-CONV4-ROW-TILE-H20-DEV-R2.status"
python3 - "${HC44_PROFILE}/HC-CV44-POST-PROFILE-SUMMARY-R2.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r['status'] == 'PASS'
assert r['watched_convolutions']['conv_2']['mean_ms'] < 0.6
assert r['watched_convolutions']['conv_4']['mean_ms'] >= 0.9
PY
test ! -e "${OUT}" || exit 3
test ! -e "${BUILD}" || exit 3
test "$(git -C "${SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
git -C "${SRC}" diff --check
test "$(git -C "${SRC}" diff --binary HEAD | sha256sum | cut -d' ' -f1)" = 9af07fbe553278cffa0dbd6c0272951d85ce783781ff39da71014999da19203e
printf '%s  %s\n' \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  3b6faf2b259eb9dd46fffc40718c394049393bf660062185ad42f35682cf9ca2 "${PARENT_BENCH}" \
  b2aac4b65bd27234e0dddf16fe1c899531dce8365498b516ea4b78281b084ff2 "${PARENT_DUMP}" \
  72587f0a4805cfec75cf18c556a2b903dbbca929b7cc8b95fbca548a25dbf7c6 "${PARENT_BATCH}" \
  5f3ed50b647ebb77afc04f1b9b90c0f906bd45db0bf3ebd742c76db75b5370f1 "${BENCH_SRC}" \
  352b5788bc1cc9f6df0dac635e2854b67963b4905994a3ed979547a61f9a826b "${DUMP_SRC}" \
  579f4d8e7686ce08df98aa5307278cd18ec91f77c85e479390ad2cb34084e2e6 "${BATCH_SRC}" \
  4c5d1d3b523bc6ae3548dab7cb39208fc7cfe442460f77754da060385ed60420 "${PATTERN_SRC}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/bin" "${OUT}/correctness/synthetic" "${OUT}/correctness/patterns" \
  "${OUT}/correctness/fixed100" "${OUT}/logs" "${OUT}/raw" "${OUT}/phase" \
  "${OUT}/source_snapshot" "${OUT}/disassembly"
cp "${STAGE}/protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv46_screen_r1.py" "${OUT}/analyze_hc_cv46_screen_r1.py"
cp "${STAGE}/HC-CV46-CONV4-W63-NPAR-DEV-R1.sh" "${OUT}/runner.sh"
git -C "${SRC}" diff --binary HEAD > "${OUT}/HC-CV46-CUMULATIVE-SOURCE-R1.patch"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/"
cp "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp" "${OUT}/source_snapshot/"
cp "${PARENT_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/parent_convolution_3x3_winograd_fp16s.h"
{
  date --iso-8601=seconds
  uname -a
  lscpu
  /usr/bin/c++ --version
  cmake --version
  python3 --version
  uptime
  free -h
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80
} > "${OUT}/host_preflight.txt"

python3 - "${OUT}/path_audit.json" <<'PY'
import json, sys
report = {
    'layer': 'conv_4',
    'runtime_algorithm': 'Winograd F(6x6,3x3)',
    'proof': {
        'pipeline': 'num_input=16,num_output=8 creates only weight_winograd63_data',
        'forward': 'F43 preference falls back to non-empty F63 weights',
        'HC45_negative_trace': 'direct conv3x3s1_pack8 exact-shape hit count was zero',
    },
    'shape': {'M': 8, 'N': 729, 'K': 16, 'B': 64, 'w_tiles': 27, 'h_tiles': 27},
    'stock_tiles': {'TILE_M': 8, 'TILE_N': 732, 'TILE_K': 16, 'nn_M': 1, 'nn_N': 1, 'nn_K': 1},
    'stock_parallelism': {
        'input_outer_tasks': 1,
        'input_inner_channel_pack_tasks': 2,
        'gemm_output_tasks': 1,
        'eight_core_utilization_ceiling': '2/8 input; 1/8 GEMM+output',
    },
    'historic_hc_cv09_ms': {'default_f63_median': 0.454395, 'explicit_f63_median': 0.453903, 'f43_median': 0.776951, 'sgemm_median': 0.806014},
    'candidate_working_set_bytes_per_task': {
        't32': 32 * 64 * 16 * 2 + 32 * 64 * 8 * 2,
        't48': 48 * 64 * 16 * 2 + 48 * 64 * 8 * 2,
        't64': 64 * 64 * 16 * 2 + 64 * 64 * 8 * 2,
        't92': 92 * 64 * 16 * 2 + 92 * 64 * 8 * 2,
    },
    'l2_bytes_per_core': 524288,
}
open(sys.argv[1], 'w').write(json.dumps(report, indent=2) + '\n')
PY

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
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv46" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv46" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv46" batch_build
compile_runner "${PATTERN_SRC}" "${OUT}/bin/ncnn_dump_pattern_hc_cv46" pattern_build
/usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
  -I"${PARENT_SRC}/src" -I"${PARENT_BUILD}/src" "${PATTERN_SRC}" \
  -o "${OUT}/bin/ncnn_dump_pattern_parent_hc_cv44" "${PARENT_BUILD}/src/libncnn.a" \
  -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so /usr/lib/aarch64-linux-gnu/libpthread.so \
  > "${OUT}/logs/pattern_parent_build.stdout.log" 2> "${OUT}/logs/pattern_parent_build.stderr.log"

OBJ=${BUILD}/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
objdump -d -C "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.disassembly.txt"
nm -C -S --size-sort "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.nm.txt"
python3 - "${OUT}" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
src = (out / 'source_snapshot' / 'convolution_3x3_winograd_fp16s.h').read_text()
parent = (out / 'source_snapshot' / 'parent_convolution_3x3_winograd_fp16s.h').read_text()
checks = {
    'single_f63_definition': src.count('static void conv3x3s1_winograd63_fp16sa(') == 1,
    'exact_shape_guard': 'M == 8 && N == 729 && K == 16 && outw == 160 && outh == 160' in src,
    'candidate_set_exact': all(x in src for x in ('== 32', '== 48', '== 64', '== 92')),
    'parallel_m_times_n': 'ppij < nn_M * nn_N' in src,
    'k_loop_unchanged': src.count('for (int k = 0; k < K; k += TILE_K)') == parent.count('for (int k = 0; k < K; k += TILE_K)') + 1,
    'stock_branch_retained': 'for (int ppj = 0; ppj < nn_M; ppj++)' in src,
    'phase_trace_marker': 'HC_CV46_CONV4_F63' in src,
}
assert all(checks.values()), checks
(out / 'disassembly' / 'source_shape.json').write_text(json.dumps(checks, indent=2) + '\n')
(out / 'disassembly' / 'PASS.txt').write_text('exact_shape_f63_n_parallel_stock_branch_retained\n')
PY

route_tile_n() {
  case "$1" in
    parent|c0) printf '0' ;;
    t32) printf '32' ;;
    t48) printf '48' ;;
    t64) printf '64' ;;
    t92) printf '92' ;;
    *) return 1 ;;
  esac
}

run_dump() {
  local route=$1 output=$2 fill=$3 out_bin=$4 out_json=$5 stderr_log=$6
  local binary=${OUT}/bin/ncnn_dump_output_hc_cv46
  if [[ "${route}" = parent ]]; then binary=${PARENT_DUMP}; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV46_CONV4_TILE_N="$(route_tile_n "${route}")" \
    timeout 120 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default \
    --fill "${fill}" --out-bin "${out_bin}" --out-json "${out_json}" \
    > /dev/null 2> "${stderr_log}"
}

routes=(parent c0 t32 t48 t64 t92)
outputs=(11 12 out0)
fills=("m1:-1.0" "m025:-0.25" "mzero:-0.0" "pzero:0.0" "probe:0.01337" "p025:0.25" "p1:1.0")
for spec in "${fills[@]}"; do
  tag=${spec%%:*}; fill=${spec#*:}
  for output in "${outputs[@]}"; do
    for route in "${routes[@]}"; do
      run_dump "${route}" "${output}" "${fill}" \
        "${OUT}/correctness/synthetic/${tag}_${output}_${route}.bin" \
        "${OUT}/correctness/synthetic/${tag}_${output}_${route}.json" \
        "${OUT}/logs/${tag}_${output}_${route}.stderr.log"
    done
    for route in c0 t32 t48 t64 t92; do
      cmp "${OUT}/correctness/synthetic/${tag}_${output}_parent.bin" \
        "${OUT}/correctness/synthetic/${tag}_${output}_${route}.bin"
    done
  done
done

run_pattern() {
  local route=$1 output=$2 pattern=$3 out_bin=$4 out_json=$5 stderr_log=$6
  local binary=${OUT}/bin/ncnn_dump_pattern_hc_cv46
  if [[ "${route}" = parent ]]; then binary=${OUT}/bin/ncnn_dump_pattern_parent_hc_cv44; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV46_CONV4_TILE_N="$(route_tile_n "${route}")" \
    timeout 120 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default \
    --pattern "${pattern}" --out-bin "${out_bin}" --out-json "${out_json}" \
    > /dev/null 2> "${stderr_log}"
}
patterns=(corner_tl corner_tr corner_bl corner_br edge_top edge_bottom edge_left edge_right)
for pattern in "${patterns[@]}"; do
  for output in 12 out0; do
    for route in "${routes[@]}"; do
      run_pattern "${route}" "${output}" "${pattern}" \
        "${OUT}/correctness/patterns/${pattern}_${output}_${route}.bin" \
        "${OUT}/correctness/patterns/${pattern}_${output}_${route}.json" \
        "${OUT}/logs/${pattern}_${output}_${route}.stderr.log"
    done
    for route in c0 t32 t48 t64 t92; do
      cmp "${OUT}/correctness/patterns/${pattern}_${output}_parent.bin" \
        "${OUT}/correctness/patterns/${pattern}_${output}_${route}.bin"
    done
  done
done

stream_hash() {
  local route=$1 output=$2 binary=${OUT}/bin/ncnn_batch_output_stream_hc_cv46
  if [[ "${route}" = parent ]]; then binary=${PARENT_BATCH}; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV46_CONV4_TILE_N="$(route_tile_n "${route}")" \
    timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
    2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
}
for output in "${outputs[@]}"; do
  for route in "${routes[@]}"; do
    stream_hash "${route}" "${output}" > "${OUT}/correctness/fixed100/${output}_${route}.sha256"
  done
  for route in c0 t32 t48 t64 t92; do
    cmp "${OUT}/correctness/fixed100/${output}_parent.sha256" \
      "${OUT}/correctness/fixed100/${output}_${route}.sha256"
  done
done
printf 'all_synthetic_pattern_and_fixed100_outputs_byte_identical\n' > "${OUT}/correctness/PASS.txt"

temperature_c() { awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp; }
sample_busy() {
  local t1 i1 t2 i2
  read -r t1 i1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r t2 i2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="${t1}" -v i1="${i1}" -v t2="${t2}" -v i2="${i2}" 'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print "100.000";else printf "%.3f",100*(dt-di)/dt}'
}
admit_block() {
  local attempt=$1 admission busy temp
  for admission in $(seq 1 12); do
    busy=$(sample_busy); temp=$(temperature_c)
    printf '%s,%s,%s,%s\n' "${attempt}" "${admission}" "${busy}" "${temp}" >> "${OUT}/admission_log.csv"
    if awk -v b="${busy}" -v t="${temp}" 'BEGIN{exit !(b<=20&&t<75)}'; then return 0; fi
    sleep 5
  done
  return 1
}
run_fixed() {
  local route=$1 destination=$2 stderr_log=$3 binary=${OUT}/bin/ncnn_infer_bench_hc_cv46
  if [[ "${route}" = parent ]]; then binary=${PARENT_BENCH}; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV46_CONV4_TILE_N="$(route_tile_n "${route}")" \
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
    timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${destination}" 2> "${stderr_log}"
  python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));assert x["input_samples"]==100 and x["threads"]==8 and x["warmup"]==10 and x["runs"]==1' "${destination}"
}

printf 'attempt,admission,busy_percent,temperature_c\n' > "${OUT}/admission_log.csv"
printf 'attempt,valid_block,order,status,min_temperature_c,max_temperature_c,delta_c\n' > "${OUT}/attempt_index.csv"
valid=0
sleep 10
for attempt in $(seq 1 12); do
  (( valid >= 5 )) && break
  case $((valid % 5)) in
    0) order='parent c0 t32 t48 t64 t92' ;;
    1) order='t92 t64 t48 t32 c0 parent' ;;
    2) order='c0 t64 parent t92 t32 t48' ;;
    3) order='t48 t32 t92 parent t64 c0' ;;
    *) order='t64 parent t32 c0 t92 t48' ;;
  esac
  directory=$(printf '%s/raw/attempt%02d' "${OUT}" "${attempt}")
  mkdir -p "${directory}"
  admit_block "${attempt}" || exit 5
  temperature_c > "${directory}/temperatures.txt"
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 50 > "${directory}/pre_ps.txt"
  for route in ${order}; do
    run_fixed "${route}" "${directory}/${route}.json" "${directory}/${route}.stderr.log"
    temperature_c >> "${directory}/temperatures.txt"
    sleep 1
  done
  read -r min_temp max_temp delta < <(awk 'NR==1{min=$1;max=$1}{if($1<min)min=$1;if($1>max)max=$1}END{printf "%.3f %.3f %.3f\n",min,max,max-min}' "${directory}/temperatures.txt")
  block_status=VALID
  if ! python3 - "${directory}" "${delta}" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1]); delta = float(sys.argv[2])
rows = [json.loads(p.read_text()) for p in d.glob('*.json')]
raise SystemExit(0 if len(rows) == 6 and delta <= 5 and all(
    float(x['p50_ms']) > 0 and float(x['mean_ms']) / float(x['p50_ms']) <= 1.10 and
    float(x['p50_ms']) <= 60 and float(x['p95_ms']) <= 60 for x in rows) else 1)
PY
  then
    block_status=INVALID_GROSS_CONTAMINATION
  else
    valid=$((valid + 1))
  fi
  printf '%s,%s,%s,%s,%s,%s,%s\n' "${attempt}" "${valid}" "${order// /-}" "${block_status}" \
    "${min_temp}" "${max_temp}" "${delta}" >> "${OUT}/attempt_index.csv"
done
(( valid == 5 )) || exit 6

for route in c0 t32 t48 t64 t92; do
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV46_CONV4_TILE_N="$(route_tile_n "${route}")" HC_CV46_PHASE_TRACE=1 \
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
    timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_infer_bench_hc_cv46" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --input-size 640 --threads 8 --packing 1 \
    --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${OUT}/phase/${route}.json" 2> "${OUT}/phase/${route}.stderr"
done

python3 "${STAGE}/analyze_hc_cv46_screen_r1.py" --out-dir "${OUT}" \
  > "${OUT}/summary.stdout.log" 2> "${OUT}/summary.stderr.log"
cat "${OUT}/summary.stdout.log"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'parent_video_decision='; cat "${HC44_VIDEO}/decision.txt"
  printf 'profile_status='; head -n 1 "${HC44_PROFILE}/HC-CV44-POST-VIDEO-PROFILE-R2.status"
  printf 'hc45_status='; head -n 1 "${HC45}/HC-CV45-CONV4-ROW-TILE-H20-DEV-R2.status"
  printf 'source_base_commit=56775de50990ab7f16627efdcf5529b49541206f\n'
  printf 'source_diff_sha256=9af07fbe553278cffa0dbd6c0272951d85ce783781ff39da71014999da19203e\n'
  printf 'candidate_binary_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv46" | cut -d' ' -f1
  printf 'input_sha256='; sha256sum "${INPUTS}" | cut -d' ' -f1
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s complete\n' "${RUN_ID}"
