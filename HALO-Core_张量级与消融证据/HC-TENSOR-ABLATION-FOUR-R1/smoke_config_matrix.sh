#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ROOT=${PROJECT}/results/halo_tensor/HC-TENSOR-ABLATION-FOUR-R1
OUT=${ROOT}/smoke
BENCH=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/final/ncnn_infer_bench_hc_cv44
PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
MODEL=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin
INPUT=${OUT}/shared_tensor_6.bin

for path in "${BENCH}" "${PARAM}" "${MODEL}" "${INPUT}"; do test -f "${path}"; done
for path in "${OUT}/config_packing0.json" "${OUT}/config_fp16_options_off.json" \
            "${OUT}/config_threads1.json" "${OUT}/config_threads2.json" \
            "${OUT}/config_threads4.json" "${OUT}/config_threads8.json"; do
  test ! -e "${path}"
done

common=(--param "${PARAM}" --bin "${MODEL}" --input-bin "${INPUT}" --input-size 640 --warmup 2 --runs 1)
runtime_env=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1)

taskset -c 0-7 env "${runtime_env[@]}" OMP_NUM_THREADS=2 \
  "${BENCH}" "${common[@]}" --threads 8 --packing 0 > "${OUT}/config_packing0.json"
taskset -c 0-7 env "${runtime_env[@]}" OMP_NUM_THREADS=2 \
  "${BENCH}" "${common[@]}" --threads 8 --packing 1 \
    --fp16-packed 0 --fp16-storage 0 --fp16-arithmetic 0 --bf16-storage 0 \
    > "${OUT}/config_fp16_options_off.json"
for threads in 1 2 4 8; do
  taskset -c 0-7 env "${runtime_env[@]}" OMP_NUM_THREADS="${threads}" \
    "${BENCH}" "${common[@]}" --threads "${threads}" --packing 1 \
      > "${OUT}/config_threads${threads}.json"
done

python3 - "${OUT}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
names = ['config_packing0', 'config_fp16_options_off'] + [f'config_threads{x}' for x in (1,2,4,8)]
for name in names:
    row = json.loads((root / f'{name}.json').read_text())
    assert row['input_samples'] == 6 and row['runs'] == 1
    print(name, row['mean_ms'], row['output_shape'])
PY
