#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ID=HC-COCO-VAL2017-FOUR-R1
STAGE=${PROJECT}/scripts/experiments/${ID}
ROOT=${PROJECT}/results/halo_accuracy/${ID}
BUILD=${ROOT}/build
SMOKE=${ROOT}/smoke
FORMAL=${ROOT}/formal
STATUS=${ROOT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

CPP=${STAGE}/halo_hc_cv44_coco_predict.cpp
MAKE_META=${STAGE}/make_meta_tsv.py
COMPARE=${STAGE}/compare_prediction_sets.py
EVALUATE=${STAGE}/evaluate_accuracy.py
PROTOCOL=${STAGE}/protocol.preregistered.json

SRC=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1
NCNN_BUILD=${SRC}/build-release-hc-cv44-dev-r1
NCNN_LIB=${NCNN_BUILD}/src/libncnn.a
PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
MODEL=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin

TENSOR=${PROJECT}/results/ablation/r4_cocofull_img640_tensors.bin
META_JSON=${PROJECT}/results/json/r4_cocofull_img640_tensors.json
DATA_YAML=${PROJECT}/datasets/coco2017/val2017.yaml
ANNOTATIONS=${PROJECT}/datasets/coco2017/annotations/instances_val2017.json
PYTORCH_REPORT=${PROJECT}/results/json/val_coco_val2017_full_yolo11n_pt.json
ORT_REPORT=${PROJECT}/results/json/val_coco_val2017_full_yolo11n_ort_fp32.json
PRELIM_REPORT=${PROJECT}/results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json
REFERENCE_REPORT=${PROJECT}/results/halo_conv/HC-CV12-QAT/HC-CV12-QAT-CPU-INT8-FULLVAL-R1.json
REFERENCE_PREDICTIONS=${PROJECT}/results/halo_conv/HC-CV12-QAT/HC-CV12-QAT-CPU-INT8-FULLVAL-R1_predictions.json.gz
TENSOR_SHA=def82992079ed2218668ad582b811853bfeaeed897d58f2af511cab0f37e9e22

on_exit() {
  code=$?
  trap - EXIT
  {
    printf 'experiment_id=%s\n' "${ID}"
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

required=("${CPP}" "${MAKE_META}" "${COMPARE}" "${EVALUATE}" "${PROTOCOL}"
          "${SRC}/.git" "${NCNN_LIB}" "${PARAM}" "${MODEL}" "${TENSOR}" "${META_JSON}"
          "${DATA_YAML}" "${ANNOTATIONS}" "${PYTORCH_REPORT}" "${ORT_REPORT}"
          "${PRELIM_REPORT}" "${REFERENCE_REPORT}" "${REFERENCE_PREDICTIONS}"
          "${ROOT}/preflight/tensor.sha256")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing required path: %s\n' "${path}" >&2; exit 2; }
done
test ! -e "${STATUS}" || exit 3
test ! -e "${BUILD}" || exit 3
test ! -e "${SMOKE}" || exit 3
test ! -e "${FORMAL}" || exit 3

printf '%s  %s\n' \
  60e2ad4b487ef30c04f80d7c534b4f6a9ea1c974b420b076079ef85d20c59ad9 "${CPP}" \
  4302d1f5757461b5db5dc6413385963bace9593118bcfc7c88612b68bfb9c81b "${MAKE_META}" \
  d2652eb234fcea72281af6e2e0080ecffb8f4be82679ae05471170d9bd07a9d5 "${COMPARE}" \
  4272cb0128b14fe484996f96e0d2f422bd772d0652a0fcfa8d9403b6a3017a26 "${EVALUATE}" \
  fc8ead8690ba209d2683f38f7c0669fb45514a9de938ccf34c16afa9a46a1377 "${PROTOCOL}" \
  0907913c5171b123b7dbf102a6aae609bcac6563768a17a6a65d38ecb20e621e "${NCNN_LIB}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL}" \
  7b20e1ba259941ec5dc95dc91e107b82b50ff060d70508750e6577c7dd49ad8e "${META_JSON}" \
  add6ad3c45ab82ee1507f3417414bf22df3f6237e8accad5dc0cdb81ae9eda73 "${DATA_YAML}" \
  e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f "${ANNOTATIONS}" \
  e9d10a3031885d12b827ada0b78ba1be9ee0128e0fbf41b96eb0b47c718f1d26 "${PYTORCH_REPORT}" \
  2fae777a7c9b563e119eff34cc835273bc6312dc9b2738de51de338d9a2fe463 "${ORT_REPORT}" \
  3368870227bc67b9c6c9e1e4634f1603e749f425b323210bcd509f0a38819798 "${PRELIM_REPORT}" \
  9d91c0289697b9b7937fbe030bd45140912afdec33beeb1077ea5b8a830ddb8e "${REFERENCE_REPORT}" \
  036f19d2c6861668a96e08f812705066259ab6551c939d0df59cd2ded2a087bc "${REFERENCE_PREDICTIONS}" \
  | sha256sum --check --strict

test "$(stat -c %s "${TENSOR}")" = 24576000020
grep -qx "${TENSOR_SHA}  ${TENSOR}" "${ROOT}/preflight/tensor.sha256"
first_sha=$(dd if="${TENSOR}" bs=1 skip=20 count=4915200 status=none | sha256sum | cut -d' ' -f1)
test "${first_sha}" = 283aa059962794ce12f4ba803f31ee77823c43ce514b4837f2abc00bf8d2ae6c
test "$(git -C "${SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
test "$(git -C "${SRC}" diff --binary | sha256sum | cut -d' ' -f1)" = cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e

mkdir -p "${BUILD}" "${SMOKE}" "${FORMAL}/frozen_scripts" "${FORMAL}/common" "${FORMAL}/logs"
cp "${CPP}" "${MAKE_META}" "${COMPARE}" "${EVALUATE}" "${FORMAL}/frozen_scripts/"
cp "${PROTOCOL}" "${FORMAL}/protocol.preregistered.json"
{
  date --iso-8601=seconds
  uname -a
  lscpu
  free -h
  python3 --version
  /usr/bin/c++ --version | head -n 1
  for cpu in $(seq 0 7); do printf 'cpu%s=' "${cpu}"; cat "/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor"; done
  ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -n 80 || true
} > "${FORMAL}/host_preflight.txt"
test "$(for cpu in $(seq 0 7); do cat "/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor"; done | sort -u)" = performance

python3 "${MAKE_META}" --input "${META_JSON}" \
  --output "${FORMAL}/common/coco_val2017_5000.tsv" \
  --manifest "${FORMAL}/common/coco_val2017_5000.manifest.json"

/usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -fopenmp -std=gnu++17 \
  -I"${SRC}/src" -I"${NCNN_BUILD}/src" -I"${PROJECT}/src/ncnn" \
  "${CPP}" -o "${BUILD}/halo_hc_cv44_coco_predict" \
  "${NCNN_LIB}" -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
  /usr/lib/aarch64-linux-gnu/libpthread.so \
  > "${FORMAL}/logs/compile.stdout.log" 2> "${FORMAL}/logs/compile.stderr.log"
sha256sum "${BUILD}/halo_hc_cv44_coco_predict" > "${FORMAL}/runner.sha256"

env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
    -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
    HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  timeout 900 taskset -c 0-7 "${BUILD}/halo_hc_cv44_coco_predict" \
    --param "${PARAM}" --bin "${MODEL}" --input-bin "${TENSOR}" \
    --meta-tsv "${FORMAL}/common/coco_val2017_5000.tsv" \
    --predictions "${SMOKE}/${ID}_smoke20_predictions.json" \
    --stats-json "${SMOKE}/${ID}_smoke20_runner_stats.json" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --limit 20 \
    --conf 0.001 --iou 0.7 --topk 30000 --max-keep 300 \
    > "${SMOKE}/runner.stdout.log" 2> "${SMOKE}/runner.stderr.log"

python3 "${COMPARE}" \
  --candidate "${SMOKE}/${ID}_smoke20_predictions.json" \
  --reference "${REFERENCE_PREDICTIONS}" --meta-json "${META_JSON}" --limit 20 \
  --score-atol 0.00001 --bbox-atol 0.001 \
  --output "${SMOKE}/${ID}_smoke20_comparison.json" \
  > "${SMOKE}/comparison.stdout.log" 2> "${SMOKE}/comparison.stderr.log"

env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
    -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
    HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  timeout 3600 taskset -c 0-7 "${BUILD}/halo_hc_cv44_coco_predict" \
    --param "${PARAM}" --bin "${MODEL}" --input-bin "${TENSOR}" \
    --meta-tsv "${FORMAL}/common/coco_val2017_5000.tsv" \
    --predictions "${FORMAL}/${ID}_predictions.json" \
    --stats-json "${FORMAL}/${ID}_runner_stats.json" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --limit 0 \
    --conf 0.001 --iou 0.7 --topk 30000 --max-keep 300 \
    > "${FORMAL}/logs/runner.stdout.log" 2> "${FORMAL}/logs/runner.stderr.log"

timeout 1200 python3 "${EVALUATE}" \
  --predictions "${FORMAL}/${ID}_predictions.json" --annotations "${ANNOTATIONS}" \
  --meta-json "${META_JSON}" --tensor-bin "${TENSOR}" --tensor-sha256 "${TENSOR_SHA}" \
  --data-yaml "${DATA_YAML}" --param "${PARAM}" --bin "${MODEL}" \
  --runner "${BUILD}/halo_hc_cv44_coco_predict" \
  --runner-stats "${FORMAL}/${ID}_runner_stats.json" --protocol "${FORMAL}/protocol.preregistered.json" \
  --pytorch-report "${PYTORCH_REPORT}" --ort-report "${ORT_REPORT}" \
  --preliminary-report "${PRELIM_REPORT}" --reference-final-report "${REFERENCE_REPORT}" \
  --output-json "${FORMAL}/report.json" --output-csv "${FORMAL}/four_route_accuracy_summary.csv" \
  --output-md "${FORMAL}/report.md" --map-min 0.374211065 --reference-atol 0.0002 \
  > "${FORMAL}/logs/evaluator.stdout.log" 2> "${FORMAL}/logs/evaluator.stderr.log"

gzip -n -9 -c "${FORMAL}/${ID}_predictions.json" > "${FORMAL}/${ID}_predictions.json.gz"
find "${SMOKE}" "${FORMAL}" -type f ! -name sha256sum.txt -print0 | sort -z | xargs -0 sha256sum > "${FORMAL}/sha256sum.txt"
touch "${FORMAL}/ACCURACY_COMPLETE"
