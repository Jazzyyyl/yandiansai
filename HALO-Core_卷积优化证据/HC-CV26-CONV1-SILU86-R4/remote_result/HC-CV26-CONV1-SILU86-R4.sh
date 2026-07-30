#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ORIGIN=/home/thtf/opt/ncnn_20240410
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV26-conv1-silu86-r4
BUILD_RELEASE=${SRC}/build-release
BUILD_PROFILE=${SRC}/build-profile
OUT=${PROJECT}/results/halo_conv/HC-CV26-CONV1-SILU86-R4
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV26
PARENT_PATCH=${PROJECT}/results/halo_conv/HC-CV24/final/HC-CV24-RUNTIME-SOURCE-R1.patch
PARENT_PARAM=${PROJECT}/results/halo_conv/HC-CV24/final/halo_core_hc_cv24_final.ncnn.param
MODEL_BIN=${PROJECT}/results/halo_conv/HC-CV24/final/halo_core_hc_cv24_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
P_BENCH=${PROJECT}/results/halo_conv/HC-CV24/bin/ncnn_infer_bench_hc_cv24
P_DUMP=${PROJECT}/results/halo_conv/HC-CV24/bin/ncnn_dump_output_hc_cv24
P_BATCH=${PROJECT}/results/halo_conv/HC-CV24-BATCH-CORRECTNESS-R1/bin/ncnn_batch_output_stream_final
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
PYTHON=/usr/bin/python3
STATUS=${OUT}/HC-CV26-CONV1-SILU86-R4.status
STARTED_AT=$(date --iso-8601=seconds)
BASE_COMMIT=56775de50990ab7f16627efdcf5529b49541206f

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

required=(
  "${ORIGIN}/.git" "${PARENT_PATCH}" "${PARENT_PARAM}" "${MODEL_BIN}" "${INPUTS}"
  "${P_BENCH}" "${P_DUMP}" "${P_BATCH}" "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}"
  "${STAGE}/protocol.json" "${STAGE}/protocol_R2.json" "${STAGE}/protocol_R3.json" "${STAGE}/protocol_R4.json" "${STAGE}/convolution_3x3_pack1to8_fp16s.h"
  "${STAGE}/convolution_arm_asimdhp.cpp" "${STAGE}/make_hc_cv26_graphs.py"
  "${STAGE}/analyze_hc_cv26.py" "${STAGE}/reproduce_hc_cv26.sh"
)
for path in "${required[@]}"; do
  test -e "${path}" || { echo "missing required path: ${path}" >&2; exit 2; }
done
test ! -e "${SRC}" || { echo "immutable source exists: ${SRC}" >&2; exit 3; }
test ! -e "${OUT}" || { echo "immutable output exists: ${OUT}" >&2; exit 3; }

mkdir -p "${OUT}/bin" "${OUT}/logs" "${OUT}/raw/fixed100" \
  "${OUT}/correctness/synthetic" "${OUT}/correctness/profile" "${OUT}/profile" \
  "${OUT}/trace" "${OUT}/disassembly" "${OUT}/source_snapshot" "${OUT}/video"
cp "${STAGE}/protocol_R4.json" "${OUT}/protocol.json"
cp "${STAGE}/protocol.json" "${OUT}/protocol_R1_preregistered.json"
cp "${STAGE}/protocol_R2.json" "${OUT}/protocol_R2_execution_amendment.json"
cp "${STAGE}/protocol_R3.json" "${OUT}/protocol_R3_execution_amendment.json"
cp "${STAGE}/analyze_hc_cv26.py" "${OUT}/analyze_hc_cv26.py"
cp "${STAGE}/make_hc_cv26_graphs.py" "${OUT}/make_hc_cv26_graphs.py"
cp "${STAGE}/reproduce_hc_cv26.sh" "${OUT}/reproduce_hc_cv26.sh"
cp "${STAGE}/HC-CV26-CONV1-SILU86-R4.sh" "${OUT}/HC-CV26-CONV1-SILU86-R4.sh"

echo '[A/7] Freeze inputs and host state'
printf '%s  %s\n' \
  ea4c0f2833a6765f08519b6216957a56f299305c740716385c7d3159733261ce "${PARENT_PATCH}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARENT_PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  | sha256sum --check --strict
for governor in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_governor; do
  grep -qx performance "${governor}" || { echo "non-performance governor: ${governor}" >&2; exit 4; }
done
thermal_raw=$(cat /sys/class/thermal/thermal_zone0/temp)
(( thermal_raw < 75000 )) || { echo "thermal gate failed: ${thermal_raw}" >&2; exit 4; }
lscpu -p=CPU,NODE | awk -F, '$1 !~ /^#/ && $1 >= 0 && $1 <= 7 {if ($2 != 0) bad=1; n++} END {exit !(n==8 && !bad)}'
{
  printf 'timestamp=%s\n' "$(date --iso-8601=seconds)"
  uname -a
  lscpu
  printf '\n[compiler]\n'
  /usr/bin/c++ --version
  printf '\n[cmake]\n'
  cmake --version
  printf '\n[python]\n'
  "${PYTHON}" --version
  printf '\n[governors]\n'
  for governor in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_governor; do printf '%s=' "${governor}"; cat "${governor}"; done
  printf '\n[thermal_millicelsius]\n%s\n' "${thermal_raw}"
  printf '\n[uptime]\n'
  uptime
  printf '\n[memory]\n'
  free -h
  printf '\n[disk]\n'
  df -h "${PROJECT}" "$(dirname "${SRC}")"
  printf '\n[processes]\n'
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80
} > "${OUT}/host_preflight.txt"

echo '[B/7] Rebuild source, graphs, release, and profile binaries'
git clone --no-hardlinks "${ORIGIN}" "${SRC}" \
  > "${OUT}/logs/clone.stdout.log" 2> "${OUT}/logs/clone.stderr.log"
git -C "${SRC}" checkout "${BASE_COMMIT}" \
  > "${OUT}/logs/checkout.stdout.log" 2> "${OUT}/logs/checkout.stderr.log"
git -C "${SRC}" apply "${PARENT_PATCH}"
git -C "${SRC}" add -A
cp "${STAGE}/convolution_3x3_pack1to8_fp16s.h" "${SRC}/src/layer/arm/convolution_3x3_pack1to8_fp16s.h"
cp "${STAGE}/convolution_arm_asimdhp.cpp" "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp"
mapfile -t incremental_files < <(git -C "${SRC}" diff --name-only | sort)
expected_files=(src/layer/arm/convolution_3x3_pack1to8_fp16s.h src/layer/arm/convolution_arm_asimdhp.cpp)
[[ "${incremental_files[*]}" == "${expected_files[*]}" ]] || {
  printf 'unexpected incremental files: %s\n' "${incremental_files[*]}" >&2
  exit 5
}
git -C "${SRC}" diff --binary > "${OUT}/HC-CV26-FINAL-SOURCE-R1.patch"
git -C "${SRC}" diff --binary HEAD > "${OUT}/HC-CV26-CUMULATIVE-SOURCE-R1.patch"
git -C "${SRC}" diff --binary HEAD | sha256sum | cut -d' ' -f1 > "${OUT}/cumulative_source_patch.sha256"
cp "${SRC}/src/layer/arm/convolution_3x3_pack1to8_fp16s.h" "${OUT}/source_snapshot/"
cp "${SRC}/src/layer/arm/convolution_arm_asimdhp.cpp" "${OUT}/source_snapshot/"

"${PYTHON}" "${STAGE}/make_hc_cv26_graphs.py" --source "${PARENT_PARAM}" --out-dir "${OUT}/graphs"
cmp "${PARENT_PARAM}" "${OUT}/graphs/hc_cv26_c0.ncnn.param"

configure_build() {
  local build=$1 benchmark=$2 tag=$3
  cmake -S "${SRC}" -B "${build}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON \
    -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
    -DNCNN_ARM82FP16FML=ON -DNCNN_INT8=ON -DNCNN_BF16=ON \
    -DNCNN_BENCHMARK="${benchmark}" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    > "${OUT}/logs/${tag}_cmake.stdout.log" 2> "${OUT}/logs/${tag}_cmake.stderr.log"
  cmake --build "${build}" --target ncnn -- -j8 \
    > "${OUT}/logs/${tag}_build.stdout.log" 2> "${OUT}/logs/${tag}_build.stderr.log"
}
configure_build "${BUILD_RELEASE}" OFF release
configure_build "${BUILD_PROFILE}" ON profile
cp "${BUILD_RELEASE}/compile_commands.json" "${OUT}/compile_commands.release.json"
cp "${BUILD_PROFILE}/compile_commands.json" "${OUT}/compile_commands.profile.json"

compile_runner() {
  local build=$1 source_file=$2 output_file=$3 log_tag=$4
  /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
    -I"${SRC}/src" -I"${build}/src" "${source_file}" -o "${output_file}" \
    "${build}/src/libncnn.a" -lpthread \
    /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
    /usr/lib/aarch64-linux-gnu/libpthread.so \
    > "${OUT}/logs/${log_tag}.stdout.log" 2> "${OUT}/logs/${log_tag}.stderr.log"
}
compile_runner "${BUILD_RELEASE}" "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv26" release_bench_build
compile_runner "${BUILD_RELEASE}" "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv26" release_dump_build
compile_runner "${BUILD_RELEASE}" "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv26" release_batch_build
compile_runner "${BUILD_PROFILE}" "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv26_profile" profile_bench_build
compile_runner "${BUILD_PROFILE}" "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv26_profile" profile_dump_build

OBJ=${BUILD_RELEASE}/src/CMakeFiles/ncnn.dir/layer/arm/convolution_arm_asimdhp.cpp.o
objdump -d -C "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.disassembly.txt"
nm -C -S --size-sort "${OBJ}" > "${OUT}/disassembly/convolution_arm_asimdhp.nm.txt"

echo '[C/7] Execute four-way byte-identity gates'
fills=("m1:-1.0" "m025:-0.25" "mzero:-0.0" "pzero:0.0" "probe:0.01337" "p025:0.25" "p1:1.0")
for spec in "${fills[@]}"; do
  tag=${spec%%:*}
  fill=${spec#*:}
  timeout 120 taskset -c 0-7 "${P_DUMP}" \
    --param "${PARENT_PARAM}" --bin "${MODEL_BIN}" --output out0 --input-size 640 \
    --threads 8 --packing 1 --precision default --fill "${fill}" \
    --out-bin "${OUT}/correctness/synthetic/${tag}_out0_p.bin" \
    --out-json "${OUT}/correctness/synthetic/${tag}_out0_p.json" \
    > "${OUT}/logs/${tag}_out0_p.stdout.log" 2> "${OUT}/logs/${tag}_out0_p.stderr.log"
  for variant in c0 f1; do
    timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv26" \
      --param "${OUT}/graphs/hc_cv26_${variant}.ncnn.param" --bin "${MODEL_BIN}" \
      --output out0 --input-size 640 --threads 8 --packing 1 --precision default --fill "${fill}" \
      --out-bin "${OUT}/correctness/synthetic/${tag}_out0_${variant}.bin" \
      --out-json "${OUT}/correctness/synthetic/${tag}_out0_${variant}.json" \
      > "${OUT}/logs/${tag}_out0_${variant}.stdout.log" \
      2> "${OUT}/logs/${tag}_out0_${variant}.stderr.log"
    timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv26" \
      --param "${OUT}/graphs/hc_cv26_${variant}.ncnn.param" --bin "${MODEL_BIN}" \
      --output 2 --input-size 640 --threads 8 --packing 1 --precision default --fill "${fill}" \
      --out-bin "${OUT}/correctness/synthetic/${tag}_2_${variant}.bin" \
      --out-json "${OUT}/correctness/synthetic/${tag}_2_${variant}.json" \
      > "${OUT}/logs/${tag}_2_${variant}.stdout.log" \
      2> "${OUT}/logs/${tag}_2_${variant}.stderr.log"
  done
  cmp "${OUT}/correctness/synthetic/${tag}_out0_p.bin" "${OUT}/correctness/synthetic/${tag}_out0_c0.bin"
  cmp "${OUT}/correctness/synthetic/${tag}_out0_c0.bin" "${OUT}/correctness/synthetic/${tag}_out0_f1.bin"
  cmp "${OUT}/correctness/synthetic/${tag}_2_c0.bin" "${OUT}/correctness/synthetic/${tag}_2_f1.bin"
done

STREAM_DIR=${OUT}/correctness/.streams
mkdir "${STREAM_DIR}"
run_batch() {
  local variant=$1 output=$2 destination=$3
  local runner param
  case "${variant}" in
    p) runner=${P_BATCH}; param=${PARENT_PARAM} ;;
    c0|f1) runner=${OUT}/bin/ncnn_batch_output_stream_hc_cv26; param=${OUT}/graphs/hc_cv26_${variant}.ncnn.param ;;
    *) return 9 ;;
  esac
  timeout 180 taskset -c 0-7 "${runner}" --param "${param}" --bin "${MODEL_BIN}" \
    --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
    > "${destination}" 2> "${OUT}/logs/fixed100_${output}_${variant}.stderr.log"
}
for variant in p c0 f1; do run_batch "${variant}" out0 "${STREAM_DIR}/out0_${variant}.stream"; done
for variant in c0 f1; do run_batch "${variant}" 2 "${STREAM_DIR}/2_${variant}.stream"; done
cmp "${STREAM_DIR}/out0_p.stream" "${STREAM_DIR}/out0_c0.stream"
cmp "${STREAM_DIR}/out0_c0.stream" "${STREAM_DIR}/out0_f1.stream"
cmp "${STREAM_DIR}/2_c0.stream" "${STREAM_DIR}/2_f1.stream"
for variant in p c0 f1; do sha256sum "${STREAM_DIR}/out0_${variant}.stream" > "${OUT}/correctness/fixed100_out0_${variant}.sha256"; done
for variant in c0 f1; do sha256sum "${STREAM_DIR}/2_${variant}.stream" > "${OUT}/correctness/fixed100_2_${variant}.sha256"; done
stat -c '%n %s bytes' "${STREAM_DIR}"/*.stream > "${OUT}/correctness/fixed100_stream_sizes.txt"
printf 'P=C0 out0 PASS\nC0=F1 out0 PASS\nC0=F1 blob2 PASS\n' > "${OUT}/correctness/fixed100_comparisons.txt"
rm -f "${STREAM_DIR}"/*.stream
rmdir "${STREAM_DIR}"

for variant in c0 f1; do
  timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv26_profile" \
    --param "${OUT}/graphs/hc_cv26_${variant}.ncnn.param" --bin "${MODEL_BIN}" \
    --output out0 --input-size 640 --threads 8 --packing 1 --precision default --fill 0.01337 \
    --out-bin "${OUT}/correctness/profile/probe_out0_${variant}.bin" \
    --out-json "${OUT}/correctness/profile/probe_out0_${variant}.json" \
    > "${OUT}/logs/profile_correctness_${variant}.stdout.log" \
    2> "${OUT}/logs/profile_correctness_${variant}.stderr.log"
  cmp "${OUT}/correctness/synthetic/probe_out0_${variant}.bin" \
      "${OUT}/correctness/profile/probe_out0_${variant}.bin"
done

echo '[D/7] Run branch, disassembly, and 300-frame profile audit'
for variant in c0 f1; do
  HC_CV26_TRACE_HITS=1 timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv26_profile" \
    --param "${OUT}/graphs/hc_cv26_${variant}.ncnn.param" --bin "${MODEL_BIN}" \
    --output out0 --input-size 640 --threads 8 --packing 1 --precision default --fill 0.01337 \
    --out-bin "${OUT}/trace/${variant}.bin" --out-json "${OUT}/trace/${variant}.json" \
    > "${OUT}/trace/${variant}.stdout.log" 2> "${OUT}/trace/${variant}.stderr.log"
  cmp "${OUT}/correctness/synthetic/probe_out0_${variant}.bin" "${OUT}/trace/${variant}.bin"
  timeout 180 taskset -c 0-7 "${OUT}/bin/ncnn_infer_bench_hc_cv26_profile" \
    --param "${OUT}/graphs/hc_cv26_${variant}.ncnn.param" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 0 --runs 3 --input-bin "${INPUTS}" \
    > "${OUT}/profile/${variant}.json" 2> "${OUT}/profile/${variant}.layer.log"
done
profile_decision=$("${PYTHON}" "${STAGE}/analyze_hc_cv26.py" --mode profile --out-dir "${OUT}")
printf '%s\n' "${profile_decision}" > "${OUT}/profile_decision.txt"

freeze_evidence() {
  local decision=$1
  {
    printf 'experiment_id=HC-CV26-CONV1-SILU86-R4\n'
    printf 'decision=%s\n' "${decision}"
    printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'base_commit=%s\n' "${BASE_COMMIT}"
    printf 'parent_variant=a0_b1_c1\n'
    printf 'only_change=conv_1 exact FP16 SiLU final-q store epilogue plus removal of silu_86\n'
    printf 'formal_speed_protocol=fixed100,threads8,affinity0-7,warmup10,9_Latin_restarts\n'
    sha256sum "${PARENT_PATCH}" "${PARENT_PARAM}" "${MODEL_BIN}" "${INPUTS}" \
      "${OUT}/HC-CV26-FINAL-SOURCE-R1.patch" "${OUT}/HC-CV26-CUMULATIVE-SOURCE-R1.patch" \
      "${OUT}/graphs/hc_cv26_c0.ncnn.param" "${OUT}/graphs/hc_cv26_f1.ncnn.param" \
      "${OUT}/bin/ncnn_infer_bench_hc_cv26" "${OUT}/bin/ncnn_dump_output_hc_cv26" \
      "${OUT}/bin/ncnn_batch_output_stream_hc_cv26" "${OUT}/HC-CV26-SUMMARY-R1.json"
  } > "${OUT}/HC-CV26-MANIFEST-R4.txt"
  find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
    | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
}

if [[ "${profile_decision}" != PASS_PROFILE ]]; then
  "${PYTHON}" - "${OUT}" "${profile_decision}" <<'PY'
import json, pathlib, sys
out, decision = pathlib.Path(sys.argv[1]), sys.argv[2]
profile = json.loads((out / "HC-CV26-PROFILE-R1.json").read_text())
report = {"schema_version": 1, "experiment_id": "HC-CV26-CONV1-SILU86-R4",
          "status": "COMPLETED_PROFILE_STOP", "decision": decision,
          "profile_gate": profile, "fixed100": "NOT_RUN_PROFILE_GATE",
          "video": "NOT_RUN_PROFILE_GATE"}
(out / "HC-CV26-SUMMARY-R1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
(out / "README.md").write_text(f"# HC-CV26\n\n- 决策：`{decision}`\n- fixed-100 与视频按预注册停止规则未运行。\n")
(out / "video" / "NOT_RUN_PROFILE_GATE.txt").write_text(decision + "\n")
PY
  freeze_evidence "${profile_decision}"
  echo "HC-CV26 completed with ${profile_decision}"
  exit 0
fi

echo '[E/7] Run nine quiet-gated Latin-order fixed-100 restarts'
if pgrep -x cc1plus >/dev/null || pgrep -x cmake >/dev/null || pgrep -x make >/dev/null; then
  echo 'compiler process active before formal measurements' >&2
  exit 6
fi

temperature_c() {
  awk '{printf "%.3f", $1 / 1000.0}' /sys/class/thermal/thermal_zone0/temp
}

sample_busy() {
  local total1 idle1 total2 idle2
  read -r total1 idle1 < <(awk '$1 ~ /^cpu[0-7]$/ {for(i=2;i<=NF;i++) t+=$i; d+=$5+$6} END {print t,d}' /proc/stat)
  sleep 2
  read -r total2 idle2 < <(awk '$1 ~ /^cpu[0-7]$/ {for(i=2;i<=NF;i++) t+=$i; d+=$5+$6} END {print t,d}' /proc/stat)
  awk -v t1="${total1}" -v i1="${idle1}" -v t2="${total2}" -v i2="${idle2}" \
    'BEGIN {dt=t2-t1; di=i2-i1; if(dt<=0) print "100.000"; else printf "%.3f", 100*(dt-di)/dt}'
}

quiet_gate() {
  local restart=$1 sequence=$2 variant=$3 block_attempt=$4 attempt busy temp passed governor_ok
  for attempt in $(seq 1 12); do
    governor_ok=1
    for governor in /sys/devices/system/cpu/cpu[0-7]/cpufreq/scaling_governor; do
      grep -qx performance "${governor}" || governor_ok=0
    done
    temp=$(temperature_c)
    busy=$(sample_busy)
    passed=$(awk -v b="${busy}" -v t="${temp}" -v g="${governor_ok}" \
      'BEGIN {print (b<=20.0 && t<75.0 && g==1) ? 1 : 0}')
    printf '{"timestamp":"%s","restart":%d,"sequence":%d,"variant":"%s","block_attempt":%d,"quiet_attempt":%d,"cpu_0_7_busy_percent":%s,"temperature_c":%s,"governor_performance":%s,"load1":%s,"passed":%s}\n' \
      "$(date --iso-8601=seconds)" "${restart}" "${sequence}" "${variant}" "${block_attempt}" \
      "${attempt}" "${busy}" "${temp}" "${governor_ok}" "$(cut -d' ' -f1 /proc/loadavg)" "${passed}" \
      >> "${OUT}/system_state.jsonl"
    if [[ "${passed}" == 1 ]]; then return 0; fi
    sleep 2
  done
  return 1
}

run_fixed_one() {
  local variant=$1 destination=$2 stderr_log=$3 runner param
  case "${variant}" in
    p) runner=${P_BENCH}; param=${PARENT_PARAM} ;;
    c0|f1) runner=${OUT}/bin/ncnn_infer_bench_hc_cv26; param=${OUT}/graphs/hc_cv26_${variant}.ncnn.param ;;
    *) return 9 ;;
  esac
  timeout 180 taskset -c 0-7 "${runner}" --param "${param}" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${destination}" 2> "${stderr_log}"
  "${PYTHON}" - "${destination}" <<'PY'
import json, sys
x=json.load(open(sys.argv[1])); assert x['input_samples']==100 and x['threads']==8 and x['warmup']==10 and x['runs']==1
PY
}

orders=("p c0 f1" "c0 f1 p" "f1 p c0" "p c0 f1" "c0 f1 p" "f1 p c0" "p c0 f1" "c0 f1 p" "f1 p c0")
printf 'restart,block_attempt,order,min_temperature_c,max_temperature_c,delta_c,valid\n' > "${OUT}/block_audit.csv"
sleep 20
for restart in $(seq 1 9); do
  valid=0
  for block_attempt in $(seq 1 12); do
    attempt_dir=${OUT}/raw/attempts/rep${restart}_attempt${block_attempt}
    mkdir -p "${attempt_dir}"
    : > "${attempt_dir}/temperatures.txt"
    read -r -a sequence_variants <<< "${orders[$((restart - 1))]}"
    sequence=0
    for variant in "${sequence_variants[@]}"; do
      sequence=$((sequence + 1))
      quiet_gate "${restart}" "${sequence}" "${variant}" "${block_attempt}"
      before=$(temperature_c)
      printf '%s\n' "${before}" >> "${attempt_dir}/temperatures.txt"
      run_fixed_one "${variant}" "${attempt_dir}/seq${sequence}_${variant}.json" \
        "${attempt_dir}/seq${sequence}_${variant}.stderr.log"
      after=$(temperature_c)
      printf '%s\n' "${after}" >> "${attempt_dir}/temperatures.txt"
      sleep 2
    done
    read -r min_temp max_temp delta_temp < <(awk 'NR==1{min=$1;max=$1} {if($1<min)min=$1;if($1>max)max=$1} END{printf "%.3f %.3f %.3f\n",min,max,max-min}' "${attempt_dir}/temperatures.txt")
    if awk -v d="${delta_temp}" 'BEGIN {exit !(d<=5.0)}'; then
      printf '%d,%d,"%s",%s,%s,%s,true\n' "${restart}" "${block_attempt}" \
        "${orders[$((restart - 1))]}" "${min_temp}" "${max_temp}" "${delta_temp}" >> "${OUT}/block_audit.csv"
      sequence=0
      for variant in "${sequence_variants[@]}"; do
        sequence=$((sequence + 1))
        cp "${attempt_dir}/seq${sequence}_${variant}.json" \
          "${OUT}/raw/fixed100/rep${restart}_${sequence}_${variant}.json"
      done
      valid=1
      break
    fi
    printf '%d,%d,"%s",%s,%s,%s,false\n' "${restart}" "${block_attempt}" \
      "${orders[$((restart - 1))]}" "${min_temp}" "${max_temp}" "${delta_temp}" >> "${OUT}/block_audit.csv"
  done
  [[ "${valid}" == 1 ]] || { echo "temperature block gate failed restart ${restart}" >&2; exit 7; }
done

echo '[F/7] Apply preregistered fixed-100 decision gates'
final_decision=$("${PYTHON}" "${STAGE}/analyze_hc_cv26.py" --mode final --out-dir "${OUT}")
printf '%s\n' "${final_decision}" > "${OUT}/final_decision.txt"
if [[ "${final_decision}" == FIXED100_KEEP_PENDING_VIDEO ]]; then
  printf 'Fixed-100 passed; full-video deployment stage must run before KEEP_FINAL.\n' \
    > "${OUT}/video/VIDEO_STAGE_REQUIRED.txt"
  echo 'fixed-100 unexpectedly passed; video stage required' >&2
  exit 8
else
  printf 'decision=%s\nreason=video runs only after all fixed-100 KEEP gates pass\n' "${final_decision}" \
    > "${OUT}/video/NOT_RUN_FIXED100_GATE.txt"
fi

echo '[G/7] Freeze hashes and immutable evidence'
freeze_evidence "${final_decision}"
echo "HC-CV26 formal execution completed with ${final_decision}"
