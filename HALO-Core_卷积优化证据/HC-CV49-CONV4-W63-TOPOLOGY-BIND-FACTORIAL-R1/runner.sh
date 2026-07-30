#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV49-CONV4-W63-TOPOLOGY-BIND-FACTORIAL-R1
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV49
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
HC46=${PROJECT}/results/halo_conv/HC-CV46-CONV4-W63-NPAR-DEV-R1
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
BENCH=${HC46}/bin/ncnn_infer_bench_hc_cv46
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
for path in "${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${BENCH}" \
  "${HC46}/correctness/PASS.txt" "${HC46}/disassembly/PASS.txt" \
  "${STAGE}/protocol_r1.json" "${STAGE}/analyze_hc_cv49_r1.py" \
  "${STAGE}/HC-CV49-CONV4-W63-TOPOLOGY-BIND-FACTORIAL-R1.sh"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx SELECT_T92_FOR_FORMAL "${HC46}/decision.txt"

mkdir -p "${OUT}/raw" "${OUT}/topology" "${OUT}/correctness"
cp "${STAGE}/protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv49_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV49-CONV4-W63-TOPOLOGY-BIND-FACTORIAL-R1.sh" "${OUT}/runner.sh"
cp "${HC46}/correctness/PASS.txt" "${OUT}/correctness/inherited_PASS.txt"
cp "${HC46}/disassembly/PASS.txt" "${OUT}/correctness/inherited_disassembly_PASS.txt"

{
  lscpu -C || true
  for i in /sys/devices/system/cpu/cpu0/cache/index*; do
    printf '%s level=' "$(basename "${i}")"; cat "${i}/level"
    printf ' type='; cat "${i}/type"
    printf ' size='; cat "${i}/size"
    printf ' shared='; cat "${i}/shared_cpu_list"
  done
} > "${OUT}/topology/cache_topology.txt"

cat > "${OUT}/topology/omp_probe.cpp" <<'CPP'
#include <omp.h>
#include <sched.h>
#include <cstdio>
int main() {
#pragma omp parallel num_threads(8)
  {
    std::printf("thread=%d cpu=%d\n", omp_get_thread_num(), sched_getcpu());
  }
  return 0;
}
CPP
/usr/bin/c++ -O2 -fopenmp "${OUT}/topology/omp_probe.cpp" -o "${OUT}/topology/omp_probe"
env -u GOMP_CPU_AFFINITY OMP_PROC_BIND=FALSE taskset -c 0-7 "${OUT}/topology/omp_probe" \
  | sort > "${OUT}/topology/unbound_mapping.txt"
env GOMP_CPU_AFFINITY='0 1 2 3 4 5 6 7' OMP_PROC_BIND=TRUE taskset -c 0-7 \
  "${OUT}/topology/omp_probe" | sort > "${OUT}/topology/bound_mapping.txt"

run_route() {
  local route=$1 destination=$2 tile bind
  case "${route}" in
    t0u) tile=0; bind=0 ;;
    t0b) tile=0; bind=1 ;;
    t92u) tile=92; bind=0 ;;
    t92b) tile=92; bind=1 ;;
    *) return 2 ;;
  esac
  if [[ "${bind}" = 1 ]]; then
    env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
      HC_CV46_CONV4_TILE_N="${tile}" OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 \
      OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=TRUE \
      GOMP_CPU_AFFINITY='0 1 2 3 4 5 6 7' \
      timeout 300 taskset -c 0-7 "${BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  else
    env -u GOMP_CPU_AFFINITY HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
      HC_CV46_CONV4_TILE_N="${tile}" OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 \
      OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=FALSE \
      timeout 300 taskset -c 0-7 "${BENCH}" --param "${PARAM}" --bin "${MODEL_BIN}" \
      --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
      > "${destination}" 2> "${destination%.json}.stderr.log"
  fi
}

orders=(
  't0u t0b t92u t92b'
  't92b t92u t0b t0u'
  't0b t92b t0u t92u'
  't92u t0u t92b t0b'
  't0u t92u t0b t92b'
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

decision=$(python3 "${STAGE}/analyze_hc_cv49_r1.py" --out-dir "${OUT}")
{
  printf '# HC-CV49 topology-binding factorial\n\n'
  printf 'Decision: `%s`\n\n' "${decision}"
  printf 'Development-only: this result separates thread placement from T92 and cannot be added to deployment speed.\n'
} > "${OUT}/README.md"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'binary_sha256='; sha256sum "${BENCH}" | cut -d' ' -f1
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" \
  ! -name omp_probe -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
