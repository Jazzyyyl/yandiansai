#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV44
RUN_ID=HC-CV44-CONV2-SHAPE-FIRST-DEV-R1
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1
BUILD=${SRC}/build-release-hc-cv44-dev-r1
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
HC40=${PROJECT}/results/halo_conv/HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-DEV-R1
HC40_VIDEO=${PROJECT}/results/halo_conv/HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-FORMAL-VIDEO-R1
HC41=${PROJECT}/results/halo_conv/HC-CV41-HC40-CURRENT-PROFILE-R2
HC42=${PROJECT}/results/halo_conv/HC-CV42-CONV2-OUTLINED-H10-DEV-R1
HC43=${PROJECT}/results/halo_conv/HC-CV43-CONV2-LAYOUT-ISOLATED-DEV-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
PARENT_BENCH=${HC40}/bin/ncnn_infer_bench_hc_cv39
PARENT_DUMP=${HC40}/bin/ncnn_dump_output_hc_cv39
PARENT_BATCH=${HC40}/bin/ncnn_batch_output_stream_hc_cv39
PARENT_OBJ=/home/thtf/opt/halo_conv_20260729/HC-CV40-conv7-sparse-outlined-r1/build-release/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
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

required=("${SRC}/.git" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" \
  "${PARENT_BENCH}" "${PARENT_DUMP}" "${PARENT_BATCH}" "${PARENT_OBJ}" \
  "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" \
  "${STAGE}/protocol.json" "${STAGE}/analyze_hc_cv44_screen.py" \
  "${STAGE}/HC-CV44-CONV2-SHAPE-FIRST-DEV-R1.sh")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx KEEP_VIDEO_CONV7_SPARSE "${HC40_VIDEO}/decision.txt"
grep -qx 'exit_code=0' "${HC41}/HC-CV41-HC40-CURRENT-PROFILE-R2.status"
grep -qx DROP_OUTLINED_CONV2_SCREEN "${HC42}/decision.txt"
grep -qx DROP_LAYOUT_ISOLATED_CONV2_SCREEN "${HC43}/decision.txt"
python3 - "${HC41}/HC-CV41-PROFILE-SUMMARY-R2.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r['status'] == 'PASS'
assert r['top_convolutions'][0]['name'] == 'conv_2'
PY
test ! -e "${OUT}" || exit 3
test ! -e "${BUILD}" || exit 3
test "$(git -C "${SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
git -C "${SRC}" diff --check
test "$(git -C "${SRC}" diff --binary | sha256sum | cut -d' ' -f1)" = cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e
printf '%s  %s\n' \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  8442fe3feff64a08ad3c20b8e14559826be142b6937573d68dfed05927e51ca3 "${PARENT_BENCH}" \
  b41e81e9fa92431c10aa1aebb0cdf71a51a35e2f8f8fa939b0517c84c6c6d99e "${PARENT_DUMP}" \
  49aeff1dcee9c2a1c2131003217f8c9e7e48580d1f49ce478a92f61f68c23e52 "${PARENT_BATCH}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/bin" "${OUT}/correctness/synthetic" "${OUT}/correctness/fixed100" \
  "${OUT}/logs" "${OUT}/raw" "${OUT}/trace" "${OUT}/source_snapshot" "${OUT}/disassembly"
cp "${STAGE}/protocol.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv44_screen.py" "${OUT}/analyze_hc_cv44_screen.py"
cp "${STAGE}/HC-CV44-CONV2-SHAPE-FIRST-DEV-R1.sh" "${OUT}/runner.sh"
git -C "${SRC}" diff --binary HEAD > "${OUT}/HC-CV44-CUMULATIVE-SOURCE-R1.patch"
cp "${SRC}/src/layer/arm/convolution_3x3_pack8_fp16s.h" "${OUT}/source_snapshot/"
cp "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp" "${OUT}/source_snapshot/"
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
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv44" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv44" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv44" batch_build

OBJ=${BUILD}/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
objdump -d -C "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.disassembly.txt"
nm -C -S --size-sort "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.nm.txt"
nm -C -S --size-sort "${PARENT_OBJ}" > "${OUT}/disassembly/parent_convolution_arm_asimdhp.nm.txt"
objdump -h "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.sections.txt"
python3 - "${OUT}" <<'PY'
import json, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
src = (out / 'source_snapshot' / 'convolution_3x3_pack8_fp16s.h').read_text()
dispatch = (out / 'source_snapshot' / 'convolution_arm_asimdhp.cpp').read_text()
assert src.count('void hc_cv40_conv3x3s2_pack8_group4_thunk()') == 1
assert src.count('hc_cv44_conv3x3s2_pack8_fp16sa_neon_conv2_outlined_h10(') == 1
assert 'section(".text.hc_cv44")' in src
assert 'hc_cv44_workspace_reservation.create(322, 322, 2, elemsize, 8, opt.workspace_allocator)' in dispatch
assert 'HC_CV44_CONV2_OUTLINED' in dispatch
assert '__builtin_expect(hc_cv44_conv2_target, 0)' in dispatch
dis = (out / 'disassembly' / 'convolution_arm_asimdhp.disassembly.txt').read_text()
sections = re.findall(r'^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)', dis, re.M | re.S)
thunks = [(n, b) for n, b in sections if n == 'hc_cv40_conv3x3s2_pack8_group4_thunk']
workers = [(n, b) for n, b in sections if 'hc_cv44_conv3x3s2_pack8_fp16sa_neon_conv2_outlined_h10' in n and '_omp_fn' in n]
assert len(thunks) == 1 and len(workers) == 1
thunk = thunks[0][1]
worker = workers[0][1]
assert len(re.findall(r'\bfmla\b', thunk)) == 288
assert len(re.findall(r'\bld1\b', thunk)) == 28
assert len(re.findall(r'\bst1\b', thunk)) == 1
assert '[sp' not in thunk and '\tsp,' not in thunk
assert len(re.findall(r'\bfmla\b', worker)) == 0
assert 'hc_cv40_conv3x3s2_pack8_group4_thunk' in worker
def parse_nm(path):
    entries = {}
    for line in path.read_text().splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        try: address, size = int(parts[0], 16), int(parts[1], 16)
        except ValueError: continue
        entries[parts[3]] = {'address': address, 'size': size}
    return entries
entries = parse_nm(out / 'disassembly' / 'convolution_arm_asimdhp.nm.txt')
parent_entries = parse_nm(out / 'disassembly' / 'parent_convolution_arm_asimdhp.nm.txt')
sizes = {}
for line in (out / 'disassembly' / 'convolution_arm_asimdhp.nm.txt').read_text().splitlines():
    parts = line.split(None, 3)
    if len(parts) == 4:
        try: size = int(parts[1], 16)
        except ValueError: continue
        sizes[parts[3]] = size
worker_sizes = {n: s for n, s in sizes.items() if 'hc_cv44_conv3x3s2_pack8_fp16sa_neon_conv2_outlined_h10' in n and '_omp_fn' in n}
thunk_sizes = {n: s for n, s in sizes.items() if n == 'hc_cv40_conv3x3s2_pack8_group4_thunk'}
assert len(worker_sizes) == 1 and list(worker_sizes.values())[0] < 4096
assert list(thunk_sizes.values()) == [1388]
stock_name = next(n for n in entries if 'conv3x3s2_pack8_fp16sa_neon' in n and '_omp_fn' in n and 'hc_cv' not in n)
conv7_name = next(n for n in entries if 'hc_cv39_conv3x3s2_pack8_fp16sa_neon_conv7_sparse_padding' in n and '_omp_fn' in n)
assert entries[stock_name]['address'] == parent_entries[stock_name]['address']
assert entries[conv7_name]['address'] == parent_entries[conv7_name]['address']
assert '.text.hc_cv44' in (out / 'disassembly' / 'convolution_arm_asimdhp.sections.txt').read_text()
report = {
    'thunk_bytes': 1388,
    'worker_bytes': list(worker_sizes.values())[0],
    'worker_fmla_static': 0,
    'thunk_fmla_static': 288,
    'thunk_ld1_static': 28,
    'thunk_st1_static': 1,
    'thunk_vector_stack_spill': False,
    'stock_worker_parent_offset': parent_entries[stock_name]['address'],
    'stock_worker_candidate_offset': entries[stock_name]['address'],
    'conv7_worker_parent_offset': parent_entries[conv7_name]['address'],
    'conv7_worker_candidate_offset': entries[conv7_name]['address'],
    'layout_offsets_equal': True,
}
(out / 'disassembly' / 'code_shape.json').write_text(json.dumps(report, indent=2) + '\n')
(out / 'disassembly' / 'PASS.txt').write_text('single_thunk_no_worker_fmla_no_thunk_spill_worker_lt_4096_parent_hot_offsets_equal_pass\n')
PY

run_dump() {
  local route=$1 output=$2 fill=$3 out_bin=$4 out_json=$5 stderr_log=$6
  local binary=${PARENT_DUMP} conv2=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_dump_output_hc_cv44; fi
  if [[ "${route}" = candidate ]]; then conv2=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED="${conv2}" \
    timeout 120 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default \
    --fill "${fill}" --out-bin "${out_bin}" --out-json "${out_json}" \
    > /dev/null 2> "${stderr_log}"
}

outputs=(20 21 out0)
fills=("m1:-1.0" "m025:-0.25" "mzero:-0.0" "pzero:0.0" "probe:0.01337" "p025:0.25" "p1:1.0")
for spec in "${fills[@]}"; do
  tag=${spec%%:*}; fill=${spec#*:}
  for output in "${outputs[@]}"; do
    for route in parent control candidate; do
      run_dump "${route}" "${output}" "${fill}" \
        "${OUT}/correctness/synthetic/${tag}_${output}_${route}.bin" \
        "${OUT}/correctness/synthetic/${tag}_${output}_${route}.json" \
        "${OUT}/logs/${tag}_${output}_${route}.stderr.log"
    done
    cmp "${OUT}/correctness/synthetic/${tag}_${output}_parent.bin" \
      "${OUT}/correctness/synthetic/${tag}_${output}_control.bin"
    cmp "${OUT}/correctness/synthetic/${tag}_${output}_parent.bin" \
      "${OUT}/correctness/synthetic/${tag}_${output}_candidate.bin"
  done
done

stream_hash() {
  local route=$1 output=$2 binary=${PARENT_BATCH} conv2=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_batch_output_stream_hc_cv44; fi
  if [[ "${route}" = candidate ]]; then conv2=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED="${conv2}" \
    timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
    2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
}
for output in "${outputs[@]}"; do
  for route in parent control candidate; do
    stream_hash "${route}" "${output}" > "${OUT}/correctness/fixed100/${output}_${route}.sha256"
  done
  cmp "${OUT}/correctness/fixed100/${output}_parent.sha256" "${OUT}/correctness/fixed100/${output}_control.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_parent.sha256" "${OUT}/correctness/fixed100/${output}_candidate.sha256"
done
printf 'all_registered_outputs_byte_identical\n' > "${OUT}/correctness/PASS.txt"

env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV44_TRACE_HITS=1 \
  timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv44" \
  --param "${PARAM}" --bin "${MODEL_BIN}" --output 20 --input-size 640 --threads 8 \
  --packing 1 --precision default --fill 0.01337 --out-bin "${OUT}/trace/candidate.bin" \
  --out-json "${OUT}/trace/candidate.json" > /dev/null 2> "${OUT}/trace/candidate.stderr.log"
python3 - "${OUT}/trace/candidate.stderr.log" "${OUT}/trace/PASS.txt" <<'PY'
import pathlib, re, sys
text = pathlib.Path(sys.argv[1]).read_text()
hits = re.findall(r'HC_CV44_CONV2_HIT tile_rows=10 no_pad=1 reservation=3317888 outlined=1 layout_isolated=1 shape_first=1', text)
tasks = re.findall(
    r'HC_CV44_CONV2_TASKS tile_rows=10 no_pad=1 outlined=1 layout_isolated=1 shape_first=1 count=16 cpus=([0-9,]+) '
    r'boundary_groups_per_pq=199 direct_groups_per_pq=6201', text)
assert len(hits) == 1 and len(tasks) == 1
cpus = [int(x) for x in tasks[0].split(',')]
assert len(cpus) == 16 and set(cpus) == set(range(8))
pathlib.Path(sys.argv[2]).write_text('one_hit_16_tasks_cpus_0_7_geometry_pass\n')
PY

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
  local route=$1 destination=$2 stderr_log=$3 binary=${PARENT_BENCH} conv2=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_infer_bench_hc_cv44; fi
  if [[ "${route}" = candidate ]]; then conv2=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED="${conv2}" \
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
    0) order='parent control candidate' ;;
    1) order='candidate control parent' ;;
    2) order='control parent candidate' ;;
    3) order='candidate parent control' ;;
    *) order='parent candidate control' ;;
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
raise SystemExit(0 if len(rows) == 3 and delta <= 5 and all(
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

python3 "${STAGE}/analyze_hc_cv44_screen.py" --out-dir "${OUT}" \
  > "${OUT}/summary.stdout.log" 2> "${OUT}/summary.stderr.log"
cat "${OUT}/summary.stdout.log"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'parent_video_decision='; cat "${HC40_VIDEO}/decision.txt"
  printf 'profile_status='; head -n 1 "${HC41}/HC-CV41-HC40-CURRENT-PROFILE-R2.status"
  printf 'source_base_commit=56775de50990ab7f16627efdcf5529b49541206f\n'
  printf 'failed_parent_screen_decision='; cat "${HC42}/decision.txt"
  printf 'failed_layout_screen_decision='; cat "${HC43}/decision.txt"
  printf 'source_diff_sha256=cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e\n'
  printf 'candidate_binary_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv44" | cut -d' ' -f1
  printf 'input_sha256='; sha256sum "${INPUTS}" | cut -d' ' -f1
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s complete\n' "${RUN_ID}"
