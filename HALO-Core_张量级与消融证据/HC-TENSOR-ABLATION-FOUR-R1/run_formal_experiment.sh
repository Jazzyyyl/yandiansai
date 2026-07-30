#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ID=HC-TENSOR-ABLATION-FOUR-R1
STAGE=${PROJECT}/scripts/experiments/${ID}
ROOT=${PROJECT}/results/halo_tensor/${ID}
OUT=${ROOT}/formal
INPUT=${OUT}/shared_tensor_96.bin
INPUT_SHA=6a8aad49847089cac79ccbe835f459c5971da57adf1e76f3bb2cfe93ba28f737
PROTOCOL=${OUT}/protocol.preregistered.json
STATUS=${OUT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

ROUTE_PYTHON=/home/thtf/phytium_yolov8n/.venv/bin/python
PY_BENCH=${STAGE}/python_tensor_bench.py
PY_EQUIV=${STAGE}/python_output_equivalence.py
FORMAL_CORRECTNESS=${STAGE}/formal_internal_correctness.sh
SUMMARIZER=${STAGE}/summarize_formal.py

PYTORCH_MODEL=${PROJECT}/models/raw/yolo11n.pt
ORT_MODEL=${PROJECT}/models/onnx/yolo11n_640.onnx
PRELIM_PARAM=${PROJECT}/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param
PRELIM_MODEL=${PROJECT}/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin
PRELIM_BENCH=${PROJECT}/build/ncnn_runner/ncnn_infer_bench
FINAL_PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
FINAL_MODEL=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin
HC24_BENCH=${PROJECT}/results/halo_conv/HC-CV24/bin/ncnn_infer_bench_hc_cv24
HC32_BENCH=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/bin/ncnn_infer_bench_hc_cv32
HC40_BENCH=${PROJECT}/results/halo_conv/HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-DEV-R1/bin/ncnn_infer_bench_hc_cv39
HC44_BENCH=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/final/ncnn_infer_bench_hc_cv44
SEMANTIC_PRELIM=${ROOT}/smoke/bin/halo_tensor_semantic_preliminary
SEMANTIC_FINAL=${ROOT}/smoke/bin/halo_tensor_semantic_hc44

on_exit() {
  local code=$?
  {
    printf 'experiment_id=%s\n' "${ID}"
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

required=("${INPUT}" "${PROTOCOL}" "${PY_BENCH}" "${PY_EQUIV}" "${FORMAL_CORRECTNESS}" "${SUMMARIZER}"
          "${PYTORCH_MODEL}" "${ORT_MODEL}" "${PRELIM_PARAM}" "${PRELIM_MODEL}" "${PRELIM_BENCH}"
          "${FINAL_PARAM}" "${FINAL_MODEL}" "${HC24_BENCH}" "${HC32_BENCH}" "${HC40_BENCH}" "${HC44_BENCH}"
          "${SEMANTIC_PRELIM}" "${SEMANTIC_FINAL}")
for path in "${required[@]}"; do test -f "${path}" || { echo "missing required path: ${path}" >&2; exit 2; }; done
test ! -e "${STATUS}" || exit 3
test ! -e "${OUT}/raw" || exit 3
printf '%s  %s\n' "${INPUT_SHA}" "${INPUT}" | sha256sum --check --strict
printf '%s  %s\n' \
  0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 "${PYTORCH_MODEL}" \
  7b0b2f3a6f2357dd9c623d0027d9bd3f3af4b1613f8c9ee25567a2dd4f8f2be2 "${ORT_MODEL}" \
  226e237180f495dfc2faaa75cfd5d3fb22732b3a9647537967780527b59e5252 "${PRELIM_PARAM}" \
  78a65d1b67d0197dd1b94f79527a96a6fe7e8f8768fa03725a2f93eae6f8bb4a "${PRELIM_MODEL}" \
  6225e025c868d63fa6e8eff5bd5d215f6eefe948de9aea5a5a0d4b805255f176 "${PRELIM_BENCH}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${FINAL_PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${FINAL_MODEL}" \
  f554018749d59fb2bacac365dac6f2c71c5eceef6923538735eeb828f10d212d "${HC24_BENCH}" \
  1194a1aa08f1d959ce427381f7dd817d01bc6c3436f51423552b5f0105e90855 "${HC32_BENCH}" \
  8442fe3feff64a08ad3c20b8e14559826be142b6937573d68dfed05927e51ca3 "${HC40_BENCH}" \
  3b6faf2b259eb9dd46fffc40718c394049393bf660062185ad42f35682cf9ca2 "${HC44_BENCH}" \
  db040e3ee6f1f07853be1b51bb2f768a9e8abb173a929790fd2b13ee5b4933f1 "${SEMANTIC_PRELIM}" \
  3b250d1e0ceac64100f17daf98510b4883119eb5ef07b028e76c97963e908e77 "${SEMANTIC_FINAL}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/raw/main" "${OUT}/raw/ablation" "${OUT}/raw/threads" \
         "${OUT}/raw/semantic" "${OUT}/logs/main" "${OUT}/logs/ablation" \
         "${OUT}/logs/threads" "${OUT}/logs/semantic" "${OUT}/system"
{
  date --iso-8601=seconds
  uname -a
  lscpu
  free -h
  uptime
  "${ROUTE_PYTHON}" --version
  /usr/bin/c++ --version | head -n 1
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80 || true
} > "${OUT}/system/host_preflight.txt"

temperature_c() {
  if [[ -r /sys/class/thermal/thermal_zone0/temp ]]; then
    awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp
  else
    printf '0.000'
  fi
}

sample_busy() {
  local total1 idle1 total2 idle2
  read -r total1 idle1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r total2 idle2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="${total1}" -v i1="${idle1}" -v t2="${total2}" -v i2="${idle2}" \
    'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print "100.000";else printf "%.3f",100*(dt-di)/dt}'
}

printf 'phase,item,restart,sequence,admission_attempt,busy_percent,temperature_c,passed\n' > "${OUT}/system/admission_log.csv"
admit() {
  local phase=$1 item=$2 restart=$3 sequence=$4 attempt busy temperature passed
  for attempt in $(seq 1 12); do
    busy=$(sample_busy)
    temperature=$(temperature_c)
    passed=0
    if awk -v busy="${busy}" -v temp="${temperature}" 'BEGIN{exit !(busy<=20.0 && temp<75.0)}'; then passed=1; fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "${phase}" "${item}" "${restart}" "${sequence}" \
      "${attempt}" "${busy}" "${temperature}" "${passed}" >> "${OUT}/system/admission_log.csv"
    (( passed == 1 )) && return 0
    sleep 5
  done
  return 1
}

printf 'restart,sequence,route,start_ns,end_ns,wall_ms,temperature_before_c,temperature_after_c,exit_code,json_path\n' > "${OUT}/main_index.csv"
run_main() {
  local restart=$1 sequence=$2 route=$3
  local stem=rep${restart}_seq${sequence}_${route}
  local json_path=${OUT}/raw/main/${stem}.json
  local stdout_log=${OUT}/logs/main/${stem}.stdout.log
  local stderr_log=${OUT}/logs/main/${stem}.stderr.log
  local first_output=${OUT}/raw/main/${stem}_first.npy
  local start_ns end_ns wall_ms temp_before temp_after code
  admit main "${route}" "${restart}" "${sequence}"
  temp_before=$(temperature_c)
  start_ns=$(date +%s%N)
  set +e
  case "${route}" in
    pytorch_original_yolo11n)
      env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
        timeout 900 "${ROUTE_PYTHON}" "${PY_BENCH}" --engine pytorch --route "${route}" \
          --model "${PYTORCH_MODEL}" --input-bin "${INPUT}" --output-json "${json_path}" \
          --first-output-npy "${first_output}" --threads 8 --interop-threads 2 --warmup 10 --passes 1 \
          > "${stdout_log}" 2> "${stderr_log}"
      code=$?
      ;;
    onnxruntime_original_yolo11n)
      timeout 900 "${ROUTE_PYTHON}" "${PY_BENCH}" --engine ort --route "${route}" \
        --model "${ORT_MODEL}" --input-bin "${INPUT}" --output-json "${json_path}" \
        --first-output-npy "${first_output}" --threads 8 --interop-threads 1 --warmup 10 --passes 1 \
        > "${stdout_log}" 2> "${stderr_log}"
      code=$?
      ;;
    preliminary_final_ncnn)
      env -u OMP_NUM_THREADS -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES \
        timeout 900 "${PRELIM_BENCH}" --param "${PRELIM_PARAM}" --bin "${PRELIM_MODEL}" \
          --input-bin "${INPUT}" --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 \
          > "${json_path}" 2> "${stderr_log}"
      code=$?
      : > "${stdout_log}"
      ;;
    halo_hc_cv44_final)
      env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
          -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
          HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
        timeout 900 taskset -c 0-7 "${HC44_BENCH}" --param "${FINAL_PARAM}" --bin "${FINAL_MODEL}" \
          --input-bin "${INPUT}" --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 \
          > "${json_path}" 2> "${stderr_log}"
      code=$?
      : > "${stdout_log}"
      ;;
    *) code=2 ;;
  esac
  set -e
  end_ns=$(date +%s%N)
  temp_after=$(temperature_c)
  wall_ms=$(awk -v start="${start_ns}" -v end="${end_ns}" 'BEGIN{printf "%.3f",(end-start)/1000000.0}')
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "${restart}" "${sequence}" "${route}" \
    "${start_ns}" "${end_ns}" "${wall_ms}" "${temp_before}" "${temp_after}" "${code}" "${json_path}" \
    >> "${OUT}/main_index.csv"
  (( code == 0 )) || return "${code}"
  python3 - "${route}" "${json_path}" "${INPUT_SHA}" <<'PY'
import json, sys
route, path, expected_sha = sys.argv[1:]
x=json.load(open(path))
if route in ('pytorch_original_yolo11n','onnxruntime_original_yolo11n'):
    assert x['input']['sha256']==expected_sha and x['input']['count']==96
    assert x['warmup']==10 and x['passes']==1 and x['timing']['count']==96
else:
    assert x['input_samples']==96 and x['warmup']==10 and x['runs']==1
    assert x['threads']==8 and x['packing'] is True
assert ('stock' not in route.lower())
PY
}

for restart in 1 2 3 4; do
  case "${restart}" in
    1) order=(pytorch_original_yolo11n onnxruntime_original_yolo11n preliminary_final_ncnn halo_hc_cv44_final) ;;
    2) order=(onnxruntime_original_yolo11n preliminary_final_ncnn halo_hc_cv44_final pytorch_original_yolo11n) ;;
    3) order=(preliminary_final_ncnn halo_hc_cv44_final pytorch_original_yolo11n onnxruntime_original_yolo11n) ;;
    4) order=(halo_hc_cv44_final pytorch_original_yolo11n onnxruntime_original_yolo11n preliminary_final_ncnn) ;;
  esac
  sequence=0
  for route in "${order[@]}"; do
    sequence=$((sequence + 1))
    run_main "${restart}" "${sequence}" "${route}"
    sleep 1
  done
done

printf 'restart,sequence,route,inference_ms,decode_ms,nms_ms,semantic_core_ms,json_path\n' > "${OUT}/semantic_index.csv"
run_semantic() {
  local restart=$1 sequence=$2 route=$3
  local stem=rep${restart}_seq${sequence}_${route}
  local json_path=${OUT}/raw/semantic/${stem}.json
  local stderr_log=${OUT}/logs/semantic/${stem}.stderr.log
  admit semantic "${route}" "${restart}" "${sequence}"
  case "${route}" in
    preliminary_final_ncnn)
      env -u OMP_NUM_THREADS -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES \
        timeout 900 "${SEMANTIC_PRELIM}" --profile original_yolo --param "${PRELIM_PARAM}" \
          --bin "${PRELIM_MODEL}" --input-bin "${INPUT}" --input-size 640 --threads 8 --packing 1 \
          --warmup 10 --runs 1 --conf 0.25 --iou 0.7 --topk 1000 --max-keep 300 \
          > "${json_path}" 2> "${stderr_log}"
      ;;
    halo_hc_cv44_final)
      env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
          OMP_NUM_THREADS=2 HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
        timeout 900 taskset -c 0-7 "${SEMANTIC_FINAL}" --profile halo_d4 --param "${FINAL_PARAM}" \
          --bin "${FINAL_MODEL}" --input-bin "${INPUT}" --input-size 640 --threads 8 --packing 1 \
          --warmup 10 --runs 1 --conf 0.25 --iou 0.7 --topk 1000 --max-keep 300 \
          > "${json_path}" 2> "${stderr_log}"
      ;;
    *) return 2 ;;
  esac
  read -r inference decode nms core < <(python3 - "${json_path}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); assert x['input_samples']==96 and x['measurements']==96 and x['warmup']==10
t=x['timing']; print(t['inference']['mean_ms'],t['decode']['mean_ms'],t['nms']['mean_ms'],t['semantic_core']['mean_ms'])
PY
  )
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "${restart}" "${sequence}" "${route}" \
    "${inference}" "${decode}" "${nms}" "${core}" "${json_path}" >> "${OUT}/semantic_index.csv"
}

for restart in 1 2 3 4; do
  if (( restart % 2 == 1 )); then semantic_order=(preliminary_final_ncnn halo_hc_cv44_final)
  else semantic_order=(halo_hc_cv44_final preliminary_final_ncnn); fi
  sequence=0
  for route in "${semantic_order[@]}"; do
    sequence=$((sequence + 1))
    run_semantic "${restart}" "${sequence}" "${route}"
    sleep 1
  done
done

printf 'family,restart,sequence,role,binary,conv7,conv2,mean_ms,p50_ms,p95_ms,json_path\n' > "${OUT}/ablation_index.csv"
run_ablation() {
  local family=$1 restart=$2 sequence=$3 role=$4 binary=$5 conv7=$6 conv2=$7
  local stem=${family}_rep${restart}_seq${sequence}_${role}
  local json_path=${OUT}/raw/ablation/${stem}.json
  local stderr_log=${OUT}/logs/ablation/${stem}.stderr.log
  admit ablation "${family}_${role}" "${restart}" "${sequence}"
  env HC_CV39_CONV7_SPARSE_PAD="${conv7}" HC_CV44_CONV2_OUTLINED="${conv2}" \
      OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
    timeout 900 taskset -c 0-7 "${binary}" --param "${FINAL_PARAM}" --bin "${FINAL_MODEL}" \
      --input-bin "${INPUT}" --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 \
      > "${json_path}" 2> "${stderr_log}"
  read -r mean p50 p95 < <(python3 - "${json_path}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); assert x['input_samples']==96 and x['runs']==1 and x['warmup']==10
print(x['mean_ms'],x['p50_ms'],x['p95_ms'])
PY
  )
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "${family}" "${restart}" "${sequence}" \
    "${role}" "${binary}" "${conv7}" "${conv2}" "${mean}" "${p50}" "${p95}" "${json_path}" \
    >> "${OUT}/ablation_index.csv"
}

for family in conv1 conv7 conv2; do
  for restart in 1 2 3 4 5 6; do
    if (( restart % 2 == 1 )); then roles=(control candidate); else roles=(candidate control); fi
    sequence=0
    for role in "${roles[@]}"; do
      sequence=$((sequence + 1))
      case "${family}_${role}" in
        conv1_control) binary=${HC24_BENCH}; conv7=0; conv2=0 ;;
        conv1_candidate) binary=${HC32_BENCH}; conv7=0; conv2=0 ;;
        conv7_control) binary=${HC40_BENCH}; conv7=0; conv2=0 ;;
        conv7_candidate) binary=${HC40_BENCH}; conv7=1; conv2=0 ;;
        conv2_control) binary=${HC44_BENCH}; conv7=1; conv2=0 ;;
        conv2_candidate) binary=${HC44_BENCH}; conv7=1; conv2=1 ;;
      esac
      run_ablation "${family}" "${restart}" "${sequence}" "${role}" "${binary}" "${conv7}" "${conv2}"
      sleep 1
    done
  done
done

printf 'restart,sequence,threads,omp_threads,mean_ms,p50_ms,p95_ms,json_path\n' > "${OUT}/thread_scaling_index.csv"
for restart in 1 2 3; do
  case "${restart}" in
    1) thread_order=(1 2 4 8) ;;
    2) thread_order=(2 4 8 1) ;;
    3) thread_order=(4 8 1 2) ;;
  esac
  sequence=0
  for threads in "${thread_order[@]}"; do
    sequence=$((sequence + 1))
    stem=rep${restart}_seq${sequence}_threads${threads}
    json_path=${OUT}/raw/threads/${stem}.json
    stderr_log=${OUT}/logs/threads/${stem}.stderr.log
    admit threads "threads${threads}" "${restart}" "${sequence}"
    env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 OMP_DYNAMIC=FALSE \
        OMP_NUM_THREADS="${threads}" OMP_WAIT_POLICY=PASSIVE \
      timeout 900 taskset -c 0-7 "${HC44_BENCH}" --param "${FINAL_PARAM}" --bin "${FINAL_MODEL}" \
        --input-bin "${INPUT}" --input-size 640 --threads "${threads}" --packing 1 --warmup 10 --runs 1 \
        > "${json_path}" 2> "${stderr_log}"
    read -r mean p50 p95 < <(python3 - "${json_path}" "${threads}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); assert x['input_samples']==96 and x['threads']==int(sys.argv[2])
print(x['mean_ms'],x['p50_ms'],x['p95_ms'])
PY
    )
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "${restart}" "${sequence}" "${threads}" "${threads}" \
      "${mean}" "${p50}" "${p95}" "${json_path}" >> "${OUT}/thread_scaling_index.csv"
    sleep 1
  done
done

admit correctness pytorch_ort_full_corpus 1 1
timeout 1800 "${ROUTE_PYTHON}" "${PY_EQUIV}" --pytorch-model "${PYTORCH_MODEL}" --ort-model "${ORT_MODEL}" \
  --input-bin "${INPUT}" --output-json "${OUT}/pytorch_ort_equivalence.json" --threads 8 \
  --interop-threads 2 --warmup 3 --atol 0.01 --rtol 0.001 \
  > "${OUT}/logs/pytorch_ort_equivalence.stdout.log" 2> "${OUT}/logs/pytorch_ort_equivalence.stderr.log"

admit correctness internal_runtime_streams 1 2
timeout 1800 "${FORMAL_CORRECTNESS}" \
  > "${OUT}/logs/internal_runtime_correctness.stdout.log" \
  2> "${OUT}/logs/internal_runtime_correctness.stderr.log"

python3 "${SUMMARIZER}" --formal-dir "${OUT}"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
echo "${ID} COMPLETE"
