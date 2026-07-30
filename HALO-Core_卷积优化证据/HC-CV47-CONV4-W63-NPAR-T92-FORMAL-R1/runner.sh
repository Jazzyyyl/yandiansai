#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV47
RUN_ID=HC-CV47-CONV4-W63-NPAR-T92-FORMAL-R1
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
SCREEN=${PROJECT}/results/halo_conv/HC-CV46-CONV4-W63-NPAR-DEV-R1
PARENT=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1
HC44_VIDEO=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
P_BENCH=${PARENT}/final/ncnn_infer_bench_hc_cv44
P_BATCH=${PARENT}/final/ncnn_batch_output_stream_hc_cv44
C_BENCH=${SCREEN}/bin/ncnn_infer_bench_hc_cv46
C_DUMP=${SCREEN}/bin/ncnn_dump_output_hc_cv46
C_BATCH=${SCREEN}/bin/ncnn_batch_output_stream_hc_cv46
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

required=("${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${P_BENCH}" "${P_BATCH}" \
  "${C_BENCH}" "${C_DUMP}" "${C_BATCH}" \
  "${SCREEN}/HC-CV46-CUMULATIVE-SOURCE-R1.patch" "${SCREEN}/correctness/PASS.txt" \
  "${SCREEN}/disassembly/PASS.txt" "${SCREEN}/disassembly/source_shape.json" \
  "${SCREEN}/path_audit.json" "${SCREEN}/phase/c0.stderr" "${SCREEN}/phase/t92.stderr" \
  "${STAGE}/formal_protocol_r1.json" "${STAGE}/analyze_hc_cv47_formal_r1.py" \
  "${STAGE}/HC-CV47-CONV4-W63-NPAR-T92-FORMAL-R1.sh")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx KEEP_VIDEO_CONV2_SHAPE_FIRST "${HC44_VIDEO}/decision.txt"
grep -qx SELECT_T92_FOR_FORMAL "${SCREEN}/decision.txt"
grep -qx 'exit_code=0' "${SCREEN}/HC-CV46-CONV4-W63-NPAR-DEV-R1.status"
test ! -e "${OUT}" || exit 3
printf '%s  %s\n' \
  c63fa37cb9dc8f19e480ac2a629dfea474c6138b475a45a7a7abb3608ccf8593 "${C_BENCH}" \
  764b643939d5391d409e2f643c2d7d90feb67e1b30a4bced84581423c6af7d95 "${C_DUMP}" \
  ae36b38f101066f6eac755ae76570ee2e9906f2060ac38e9553f21e079f3f53f "${C_BATCH}" \
  9af07fbe553278cffa0dbd6c0272951d85ce783781ff39da71014999da19203e "${SCREEN}/HC-CV46-CUMULATIVE-SOURCE-R1.patch" \
  f4fdedf8000608fc98e9a73a9abd312ab0ae4f2c009019caae57ddb685a5e569 "${SCREEN}/HC-CV46-CONV4-W63-NPAR-SCREEN-R1.json" \
  3b99f11360cd7caaafef5c9b7548c74f51e8963fd5ccd68b611d66a9c31c07c4 "${SCREEN}/correctness/PASS.txt" \
  bec8e8462c208b018ab01e8354873588adc9c2c71a9c64876d5d881f0f22f53b "${SCREEN}/disassembly/PASS.txt" \
  a1ac23f4405998c9c033e3762ff8a0599fd38d6fe46a594b1084845c15afe52b "${SCREEN}/disassembly/source_shape.json" \
  a00f780d66d1b6afa0b7870fcdde6c9eaa6e381f956de206122d013575d44c29 "${SCREEN}/path_audit.json" \
  3b6faf2b259eb9dd46fffc40718c394049393bf660062185ad42f35682cf9ca2 "${P_BENCH}" \
  72587f0a4805cfec75cf18c556a2b903dbbca929b7cc8b95fbca548a25dbf7c6 "${P_BATCH}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "${INPUTS}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/correctness/fixed100" "${OUT}/trace" "${OUT}/disassembly" \
  "${OUT}/logs" "${OUT}/raw" "${OUT}/final"
cp "${STAGE}/formal_protocol_r1.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv47_formal_r1.py" "${OUT}/analyze_hc_cv47_formal_r1.py"
cp "${STAGE}/HC-CV47-CONV4-W63-NPAR-T92-FORMAL-R1.sh" "${OUT}/runner.sh"
cp "${SCREEN}/decision.txt" "${OUT}/screen_decision.txt"
cp "${SCREEN}/correctness/PASS.txt" "${OUT}/correctness/inherited_PASS.txt"
cp "${SCREEN}/disassembly/PASS.txt" "${SCREEN}/disassembly/source_shape.json" "${OUT}/disassembly/"
cp "${SCREEN}/phase/c0.stderr" "${SCREEN}/phase/t92.stderr" "${SCREEN}/path_audit.json" "${OUT}/trace/"
printf 'f63_path_and_t92_geometry_inherited_from_hashed_hc_cv46\n' > "${OUT}/trace/PASS.txt"
cp "${SCREEN}/HC-CV46-CUMULATIVE-SOURCE-R1.patch" "${OUT}/HC-CV46-CUMULATIVE-SOURCE-R1.patch"
{
  date --iso-8601=seconds
  uname -a
  lscpu
  uptime
  free -h
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80
} > "${OUT}/host_preflight.txt"

stream_hash() {
  local route=$1 output=$2 binary=${C_BATCH} tile_n=0
  if [[ "${route}" = parent ]]; then binary=${P_BATCH}; fi
  if [[ "${route}" = candidate ]]; then tile_n=92; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV46_CONV4_TILE_N="${tile_n}" \
    timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-bin "${INPUTS}" --output "${output}" --input-size 640 --threads 8 --packing 1 \
    2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1
}
for output in 11 12 out0; do
  for route in parent c0 candidate; do
    stream_hash "${route}" "${output}" > "${OUT}/correctness/fixed100/${output}_${route}.sha256"
  done
  cmp "${OUT}/correctness/fixed100/${output}_parent.sha256" "${OUT}/correctness/fixed100/${output}_c0.sha256"
  cmp "${OUT}/correctness/fixed100/${output}_parent.sha256" "${OUT}/correctness/fixed100/${output}_candidate.sha256"
done
printf 'parent_c0_candidate_all_three_outputs_fixed100_byte_identical\n' > "${OUT}/correctness/formal_fixed100_PASS.txt"

temperature_c() { awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp; }
sample_busy() {
  local t1 i1 t2 i2
  read -r t1 i1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r t2 i2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="${t1}" -v i1="${i1}" -v t2="${t2}" -v i2="${i2}" 'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print "100.000";else printf "%.3f",100*(dt-di)/dt}'
}
admit_run() {
  local attempt=$1 route=$2 admission busy temp
  for admission in $(seq 1 12); do
    busy=$(sample_busy); temp=$(temperature_c)
    printf '%s,%s,%s,%s,%s\n' "${attempt}" "${route}" "${admission}" "${busy}" "${temp}" >> "${OUT}/admission_log.csv"
    if awk -v b="${busy}" -v t="${temp}" 'BEGIN{exit !(b<=20&&t<75)}'; then return 0; fi
    sleep 5
  done
  return 1
}
run_fixed() {
  local route=$1 destination=$2 stderr_log=$3 binary=${C_BENCH} tile_n=0
  if [[ "${route}" = parent ]]; then binary=${P_BENCH}; fi
  if [[ "${route}" = candidate ]]; then tile_n=92; fi
  env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV46_CONV4_TILE_N="${tile_n}" \
    OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
    timeout 300 taskset -c 0-7 "${binary}" --param "${PARAM}" --bin "${MODEL_BIN}" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
    > "${destination}" 2> "${stderr_log}"
  python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));assert x["input_samples"]==100 and x["threads"]==8 and x["warmup"]==10 and x["runs"]==1' "${destination}"
}

printf 'attempt,route,admission,busy_percent,temperature_c\n' > "${OUT}/admission_log.csv"
printf 'attempt,valid_restart,order,status,min_temperature_c,max_temperature_c,delta_c\n' > "${OUT}/attempt_index.csv"
valid=0
sleep 10
for attempt in $(seq 1 18); do
  (( valid >= 9 )) && break
  case $((valid % 6)) in
    0) order='parent c0 candidate' ;;
    1) order='candidate c0 parent' ;;
    2) order='c0 parent candidate' ;;
    3) order='candidate parent c0' ;;
    4) order='parent candidate c0' ;;
    *) order='c0 candidate parent' ;;
  esac
  directory=$(printf '%s/raw/attempt%02d' "${OUT}" "${attempt}")
  mkdir -p "${directory}"
  : > "${directory}/temperatures.txt"
  sequence=0
  for route in ${order}; do
    sequence=$((sequence + 1))
    admit_run "${attempt}" "${route}" || exit 5
    temperature_c >> "${directory}/temperatures.txt"
    ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 40 > "${directory}/seq${sequence}_${route}.pre_ps.txt"
    run_fixed "${route}" "${directory}/seq${sequence}_${route}.json" "${directory}/seq${sequence}_${route}.stderr.log"
    temperature_c >> "${directory}/temperatures.txt"
    sleep 1
  done
  read -r min_temp max_temp delta < <(awk 'NR==1{min=$1;max=$1}{if($1<min)min=$1;if($1>max)max=$1}END{printf "%.3f %.3f %.3f\n",min,max,max-min}' "${directory}/temperatures.txt")
  block_status=VALID
  if ! python3 - "${directory}" "${delta}" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1]); delta = float(sys.argv[2])
rows = [json.loads(p.read_text()) for p in d.glob('seq*_*.json')]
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

decision=$(python3 "${STAGE}/analyze_hc_cv47_formal_r1.py" --out-dir "${OUT}")
if [[ "${decision}" = KEEP_CONV4_W63_NPAR_T92_FIXED100 ]]; then
  cp "${PARAM}" "${OUT}/final/halo_core_hc_cv47_conv4.ncnn.param"
  cp "${MODEL_BIN}" "${OUT}/final/halo_core_hc_cv47_conv4.ncnn.bin"
  cp "${C_BENCH}" "${C_DUMP}" "${C_BATCH}" "${OUT}/final/"
  cp "${SCREEN}/HC-CV46-CUMULATIVE-SOURCE-R1.patch" "${OUT}/final/"
  printf 'HC_CV39_CONV7_SPARSE_PAD=1\nHC_CV44_CONV2_OUTLINED=1\nHC_CV46_CONV4_TILE_N=92\n' > "${OUT}/final/runtime.env"
fi
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'screen_decision='; cat "${SCREEN}/decision.txt"
  printf 'candidate_binary_sha256=c63fa37cb9dc8f19e480ac2a629dfea474c6138b475a45a7a7abb3608ccf8593\n'
  printf 'source_patch_sha256=9af07fbe553278cffa0dbd6c0272951d85ce783781ff39da71014999da19203e\n'
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  sha256sum "${STAGE}/formal_protocol_r1.json" "${STAGE}/analyze_hc_cv47_formal_r1.py" \
    "${STAGE}/HC-CV47-CONV4-W63-NPAR-T92-FORMAL-R1.sh" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" \
    "${C_BENCH}" "${OUT}/HC-CV47-CONV4-W63-NPAR-T92-FIXED100-R1.json" "${OUT}/README.md"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
