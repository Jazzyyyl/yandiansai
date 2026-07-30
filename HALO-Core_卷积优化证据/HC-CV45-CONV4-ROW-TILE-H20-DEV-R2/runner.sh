#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV45
RUN_ID=HC-CV45-CONV4-ROW-TILE-H20-DEV-R2
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV45-conv4-row-tile-h20-r2
BUILD=${SRC}/build-release-hc-cv45-dev-r2
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
HC44_FORMAL=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1
HC44_VIDEO=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3
HC44_PROFILE=${PROJECT}/results/halo_conv/HC-CV44-POST-VIDEO-PROFILE-R2
PARENT_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1
PARENT_BUILD=${PARENT_SRC}/build-release-hc-cv44-dev-r1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
PARENT_BENCH=${HC44_FORMAL}/final/ncnn_infer_bench_hc_cv44
PARENT_DUMP=${HC44_FORMAL}/final/ncnn_dump_output_hc_cv44
PARENT_BATCH=${HC44_FORMAL}/final/ncnn_batch_output_stream_hc_cv44
PARENT_OBJ=${PARENT_BUILD}/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
PATTERN_SRC=${STAGE}/ncnn_dump_pattern.cpp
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
  "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" "${PATTERN_SRC}" \
  "${STAGE}/protocol_r2.json" "${STAGE}/analyze_hc_cv45_screen_r2.py" \
  "${STAGE}/HC-CV45-CONV4-ROW-TILE-H20-R1.patch" \
  "${STAGE}/HC-CV45-CONV4-ROW-TILE-H20-DEV-R2.sh")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx KEEP_VIDEO_CONV2_SHAPE_FIRST "${HC44_VIDEO}/decision.txt"
grep -qx 'exit_code=0' "${HC44_PROFILE}/HC-CV44-POST-VIDEO-PROFILE-R2.status"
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
test "$(git -C "${SRC}" diff --binary | sha256sum | cut -d' ' -f1)" = 2201348e8f12dc884acada0228d2fe1cbca253f2140b64aa14f5d00af344026a
printf '%s  %s\n' \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  3b6faf2b259eb9dd46fffc40718c394049393bf660062185ad42f35682cf9ca2 "${PARENT_BENCH}" \
  b2aac4b65bd27234e0dddf16fe1c899531dce8365498b516ea4b78281b084ff2 "${PARENT_DUMP}" \
  72587f0a4805cfec75cf18c556a2b903dbbca929b7cc8b95fbca548a25dbf7c6 "${PARENT_BATCH}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/bin" "${OUT}/correctness/synthetic" "${OUT}/correctness/fixed100" \
  "${OUT}/logs" "${OUT}/raw" "${OUT}/trace" "${OUT}/source_snapshot" "${OUT}/disassembly"
cp "${STAGE}/protocol_r2.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv45_screen_r2.py" "${OUT}/analyze_hc_cv45_screen_r2.py"
cp "${STAGE}/HC-CV45-CONV4-ROW-TILE-H20-DEV-R2.sh" "${OUT}/runner.sh"
cp "${STAGE}/HC-CV45-CONV4-ROW-TILE-H20-R1.patch" "${OUT}/HC-CV45-INCREMENTAL-SOURCE-R1.patch"
git -C "${SRC}" diff --binary HEAD > "${OUT}/HC-CV45-CUMULATIVE-SOURCE-R1.patch"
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
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv45" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv45" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv45" batch_build
compile_runner "${PATTERN_SRC}" "${OUT}/bin/ncnn_dump_pattern_hc_cv45" pattern_build
/usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
  -I"${PARENT_SRC}/src" -I"${PARENT_BUILD}/src" "${PATTERN_SRC}" \
  -o "${OUT}/bin/ncnn_dump_pattern_parent_hc_cv44" "${PARENT_BUILD}/src/libncnn.a" \
  -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so /usr/lib/aarch64-linux-gnu/libpthread.so \
  > "${OUT}/logs/pattern_parent_build.stdout.log" 2> "${OUT}/logs/pattern_parent_build.stderr.log"

OBJ=${BUILD}/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
objdump -d -C "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.disassembly.txt"
nm -C -S --size-sort "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.nm.txt"
objdump -d -C "${PARENT_OBJ}" > "${OUT}/disassembly/parent_convolution_arm_asimdhp.disassembly.txt"
nm -C -S --size-sort "${PARENT_OBJ}" > "${OUT}/disassembly/parent_convolution_arm_asimdhp.nm.txt"
objdump -h "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.sections.txt"
python3 - "${OUT}" <<'PY'
import json, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
src = (out / 'source_snapshot' / 'convolution_3x3_pack8_fp16s.h').read_text()
assert src.count('static void conv3x3s1_pack8_fp16sa_neon(') == 1
assert 'bottom_blob.w == 162 && bottom_blob.h == 162' in src
assert 'HC_CV45_CONV4_ROW_TILE' in src
assert 'hc_cv45_row_tasks = 8' in src
assert 'outch * hc_cv45_row_tasks' in src
assert src.index('bottom_blob.w == 162') < src.index('getenv("HC_CV45_CONV4_ROW_TILE")')
def parse_sections(path):
    text = path.read_text()
    return re.findall(r'^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)', text, re.M | re.S)
c_sections = parse_sections(out / 'disassembly' / 'convolution_arm_asimdhp.disassembly.txt')
p_sections = parse_sections(out / 'disassembly' / 'parent_convolution_arm_asimdhp.disassembly.txt')
c_workers = [(n, b) for n, b in c_sections if 'conv3x3s1_pack8_fp16sa_neon' in n and '_omp_fn' in n]
p_workers = [(n, b) for n, b in p_sections if 'conv3x3s1_pack8_fp16sa_neon' in n and '_omp_fn' in n]
assert len(c_workers) == 1 and len(p_workers) == 1
c_worker = c_workers[0][1]
p_worker = p_workers[0][1]
c_fmla = len(re.findall(r'\bfmla\b', c_worker))
p_fmla = len(re.findall(r'\bfmla\b', p_worker))
assert c_fmla == p_fmla and c_fmla > 0
def vector_spills(body):
    return len(re.findall(r'\b(?:str|stp)\s+(?:q|d|s)[0-9]+.*\[sp', body))
c_spills = vector_spills(c_worker)
p_spills = vector_spills(p_worker)
assert c_spills <= p_spills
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
c_name = next(n for n in entries if 'conv3x3s1_pack8_fp16sa_neon' in n and '_omp_fn' in n)
p_name = next(n for n in parent_entries if 'conv3x3s1_pack8_fp16sa_neon' in n and '_omp_fn' in n)
report = {
    'single_s1_worker_body': True,
    'parent_worker_bytes': parent_entries[p_name]['size'],
    'candidate_worker_bytes': entries[c_name]['size'],
    'parent_worker_fmla_static': p_fmla,
    'candidate_worker_fmla_static': c_fmla,
    'parent_vector_stack_spills': p_spills,
    'candidate_vector_stack_spills': c_spills,
    'inner_fmla_count_equal': True,
    'no_new_vector_stack_spill': True,
}
(out / 'disassembly' / 'code_shape.json').write_text(json.dumps(report, indent=2) + '\n')
(out / 'disassembly' / 'PASS.txt').write_text('single_s1_worker_equal_fmla_no_new_vector_spill_shape_first_pass\n')
PY

run_dump() {
  local route=$1 output=$2 fill=$3 out_bin=$4 out_json=$5 stderr_log=$6
  local binary=${PARENT_DUMP} row_tile=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_dump_output_hc_cv45; fi
  if [[ "${route}" = candidate ]]; then row_tile=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV45_CONV4_ROW_TILE="${row_tile}" \
    timeout 120 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default \
    --fill "${fill}" --out-bin "${out_bin}" --out-json "${out_json}" \
    > /dev/null 2> "${stderr_log}"
}

outputs=(11 12 out0)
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

run_pattern() {
  local route=$1 output=$2 pattern=$3 out_bin=$4 out_json=$5 stderr_log=$6
  local binary=${OUT}/bin/ncnn_dump_pattern_parent_hc_cv44 row_tile=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_dump_pattern_hc_cv45; fi
  if [[ "${route}" = candidate ]]; then row_tile=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV45_CONV4_ROW_TILE="${row_tile}" \
    timeout 120 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --output "${output}" --input-size 640 --threads 8 --packing 1 --precision default \
    --pattern "${pattern}" --out-bin "${out_bin}" --out-json "${out_json}" \
    > /dev/null 2> "${stderr_log}"
}
patterns=(corner_tl corner_tr corner_bl corner_br edge_top edge_bottom edge_left edge_right)
for pattern in "${patterns[@]}"; do
  for output in 12 out0; do
    for route in parent control candidate; do
      run_pattern "${route}" "${output}" "${pattern}" \
        "${OUT}/correctness/synthetic/${pattern}_${output}_${route}.bin" \
        "${OUT}/correctness/synthetic/${pattern}_${output}_${route}.json" \
        "${OUT}/logs/${pattern}_${output}_${route}.stderr.log"
    done
    cmp "${OUT}/correctness/synthetic/${pattern}_${output}_parent.bin" \
      "${OUT}/correctness/synthetic/${pattern}_${output}_control.bin"
    cmp "${OUT}/correctness/synthetic/${pattern}_${output}_parent.bin" \
      "${OUT}/correctness/synthetic/${pattern}_${output}_candidate.bin"
  done
done

stream_hash() {
  local route=$1 output=$2 binary=${PARENT_BATCH} row_tile=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_batch_output_stream_hc_cv45; fi
  if [[ "${route}" = candidate ]]; then row_tile=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV45_CONV4_ROW_TILE="${row_tile}" \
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

for route in control candidate; do
  row_tile=0; [[ "${route}" = candidate ]] && row_tile=1
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    HC_CV45_CONV4_ROW_TILE="${row_tile}" HC_CV45_TRACE_HITS=1 \
    timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv45" \
    --param "${PARAM}" --bin "${MODEL_BIN}" --output 12 --input-size 640 --threads 8 \
    --packing 1 --precision default --fill 0.01337 --out-bin "${OUT}/trace/${route}.bin" \
    --out-json "${OUT}/trace/${route}.json" > /dev/null 2> "${OUT}/trace/${route}.stderr.log"
done
python3 - "${OUT}/trace/control.stderr.log" "${OUT}/trace/candidate.stderr.log" "${OUT}/trace/PASS.txt" <<'PY'
import pathlib, re, sys
control = pathlib.Path(sys.argv[1]).read_text()
candidate = pathlib.Path(sys.argv[2]).read_text()
c0 = re.findall(r'HC_CV45_CONV4_TASKS enabled=0 tile_rows=160 count=1 cpus=([0-9,-]+)', control)
c1 = re.findall(r'HC_CV45_CONV4_TASKS enabled=1 tile_rows=20 count=8 cpus=([0-9,-]+)', candidate)
assert len(c0) == 1 and len(c1) == 1
c0_cpus = [int(x) for x in c0[0].split(',')]
c1_cpus = [int(x) for x in c1[0].split(',')]
assert len(c0_cpus) == 1 and 0 <= c0_cpus[0] <= 7
assert len(c1_cpus) == 8 and set(c1_cpus) == set(range(8))
pathlib.Path(sys.argv[3]).write_text('c0_one_task_candidate_eight_tasks_cpus_0_7_pass\n')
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
  local route=$1 destination=$2 stderr_log=$3 binary=${PARENT_BENCH} row_tile=0
  if [[ "${route}" != parent ]]; then binary=${OUT}/bin/ncnn_infer_bench_hc_cv45; fi
  if [[ "${route}" = candidate ]]; then row_tile=1; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV45_CONV4_ROW_TILE="${row_tile}" \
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

python3 "${STAGE}/analyze_hc_cv45_screen_r2.py" --out-dir "${OUT}" \
  > "${OUT}/summary.stdout.log" 2> "${OUT}/summary.stderr.log"
cat "${OUT}/summary.stdout.log"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'parent_video_decision='; cat "${HC44_VIDEO}/decision.txt"
  printf 'profile_status='; head -n 1 "${HC44_PROFILE}/HC-CV44-POST-VIDEO-PROFILE-R2.status"
  printf 'source_base_commit=56775de50990ab7f16627efdcf5529b49541206f\n'
  printf 'source_diff_sha256=2201348e8f12dc884acada0228d2fe1cbca253f2140b64aa14f5d00af344026a\n'
  printf 'incremental_patch_sha256=4107328f4538ddb00a70641eb3a00eda07b8cee4fba658319c52c5e609fefe77\n'
  printf 'candidate_binary_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv45" | cut -d' ' -f1
  printf 'input_sha256='; sha256sum "${INPUTS}" | cut -d' ' -f1
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s complete\n' "${RUN_ID}"
