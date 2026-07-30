#!/usr/bin/env bash
set -u

PROJECT=/home/thtf/phytium_vision_turbo
ROOT=${PROJECT}/results/halo_tensor/HC-TENSOR-ABLATION-FOUR-R1
OUT=${ROOT}/smoke
BENCH=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/final/ncnn_infer_bench_hc_cv44
PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
MODEL=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin
INPUT=${OUT}/shared_tensor_6.bin
STATUS=${OUT}/config_smoke_r2_status.csv

for path in "${BENCH}" "${PARAM}" "${MODEL}" "${INPUT}"; do test -f "${path}" || exit 2; done
test ! -e "${STATUS}" || exit 3
for name in fp16_options_off threads1 threads2 threads4 threads8; do
  test ! -e "${OUT}/config_${name}_r2.json" || exit 3
  test ! -e "${OUT}/config_${name}_r2.stderr.log" || exit 3
done
printf 'configuration,exit_code,valid_json\n' > "${STATUS}"

run_one() {
  local name=$1 omp_threads=$2 net_threads=$3
  shift 3
  local json_path=${OUT}/config_${name}_r2.json
  local stderr_path=${OUT}/config_${name}_r2.stderr.log
  taskset -c 0-7 env HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
    OMP_NUM_THREADS="${omp_threads}" "${BENCH}" --param "${PARAM}" --bin "${MODEL}" \
      --input-bin "${INPUT}" --input-size 640 --threads "${net_threads}" --warmup 2 --runs 1 \
      --packing 1 "$@" > "${json_path}" 2> "${stderr_path}"
  local code=$?
  local valid=0
  if (( code == 0 )) && python3 - "${json_path}" <<'PY'
import json, sys
x=json.load(open(sys.argv[1])); assert x['input_samples']==6 and x['runs']==1 and x['mean_ms']>0
PY
  then valid=1; fi
  printf '%s,%s,%s\n' "${name}" "${code}" "${valid}" | tee -a "${STATUS}"
}

run_one fp16_options_off 2 8 --fp16-packed 0 --fp16-storage 0 --fp16-arithmetic 0 --bf16-storage 0
for threads in 1 2 4 8; do
  run_one "threads${threads}" "${threads}" "${threads}"
done

python3 - "${OUT}" "${STATUS}" <<'PY'
import csv, json, pathlib, sys
root, status = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rows = list(csv.DictReader(status.open()))
for row in rows:
    if row['valid_json'] == '1':
        x=json.loads((root/f"config_{row['configuration']}_r2.json").read_text())
        print(row['configuration'], x['mean_ms'], x['output_shape'])
threads = [row for row in rows if row['configuration'].startswith('threads')]
raise SystemExit(0 if len(threads)==4 and all(row['valid_json']=='1' for row in threads) else 1)
PY
