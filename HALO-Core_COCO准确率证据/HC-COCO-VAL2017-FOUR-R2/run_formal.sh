#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ID=HC-COCO-VAL2017-FOUR-R2
STAGE=${PROJECT}/scripts/experiments/${ID}
SOURCE_STAGE=${PROJECT}/scripts/experiments/HC-COCO-VAL2017-FOUR-R1
ROOT=${PROJECT}/results/halo_accuracy/${ID}
BUILD=${ROOT}/build
SMOKE=${ROOT}/smoke
FORMAL=${ROOT}/formal
STATUS=${ROOT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

CPP=${SOURCE_STAGE}/halo_hc_cv44_coco_predict.cpp
MAKE_META=${SOURCE_STAGE}/make_meta_tsv.py
COMPARE=${SOURCE_STAGE}/compare_prediction_sets.py
EVALUATE=${SOURCE_STAGE}/evaluate_accuracy.py
MAKE_SUBSET=${SOURCE_STAGE}/diagnostics/make_nten_subset.py
DECODE_SAME_RAW=${SOURCE_STAGE}/diagnostics/decode_halo_stream_coco.py
R1_FAILURE=${SOURCE_STAGE}/preflight_failure_report.json
PROTOCOL=${STAGE}/protocol.preregistered.json
FINALIZE=${STAGE}/finalize_r2.py

SRC=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1
NCNN_BUILD=${SRC}/build-release-hc-cv44-dev-r1
NCNN_LIB=${NCNN_BUILD}/src/libncnn.a
BATCH_STREAMER=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/final/ncnn_batch_output_stream_hc_cv44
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
TENSOR_SHA=def82992079ed2218668ad582b811853bfeaeed897d58f2af511cab0f37e9e22

on_exit() {
  code=$?
  trap - EXIT
  mkdir -p "${ROOT}"
  {
    printf 'experiment_id=%s\n' "${ID}"
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

required=("${CPP}" "${MAKE_META}" "${COMPARE}" "${EVALUATE}" "${MAKE_SUBSET}"
          "${DECODE_SAME_RAW}" "${R1_FAILURE}" "${PROTOCOL}" "${FINALIZE}"
          "${SRC}/.git" "${NCNN_LIB}" "${BATCH_STREAMER}" "${PARAM}" "${MODEL}"
          "${TENSOR}" "${META_JSON}" "${DATA_YAML}" "${ANNOTATIONS}"
          "${PYTORCH_REPORT}" "${ORT_REPORT}" "${PRELIM_REPORT}" "${REFERENCE_REPORT}"
          "${PROJECT}/results/halo_accuracy/HC-COCO-VAL2017-FOUR-R1/preflight/tensor.sha256")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing required path: %s\n' "${path}" >&2; exit 2; }
done
test ! -e "${ROOT}" || exit 3

printf '%s  %s\n' \
  60e2ad4b487ef30c04f80d7c534b4f6a9ea1c974b420b076079ef85d20c59ad9 "${CPP}" \
  4302d1f5757461b5db5dc6413385963bace9593118bcfc7c88612b68bfb9c81b "${MAKE_META}" \
  d2652eb234fcea72281af6e2e0080ecffb8f4be82679ae05471170d9bd07a9d5 "${COMPARE}" \
  4272cb0128b14fe484996f96e0d2f422bd772d0652a0fcfa8d9403b6a3017a26 "${EVALUATE}" \
  effe0c78866967d60ed73826ee845cb13350ba83f627b10b4818a1fc8fb3b286 "${MAKE_SUBSET}" \
  590fac2a66a5d580e8d035413f47ef5a1ea301cb40c975696198f4806e3273ae "${DECODE_SAME_RAW}" \
  e753df901b67eccf6a093c9d881cbf342e2263dae1c38e316b2462095c22454e "${R1_FAILURE}" \
  95fc5b27139313b6440ab0da35ef1ca2583a1aac62a0e20a615287493fb68d11 "${PROTOCOL}" \
  358b6617294e7725bbff30882e04fef175b6162a44661f6d04ff766303c5bcf6 "${FINALIZE}" \
  0907913c5171b123b7dbf102a6aae609bcac6563768a17a6a65d38ecb20e621e "${NCNN_LIB}" \
  72587f0a4805cfec75cf18c556a2b903dbbca929b7cc8b95fbca548a25dbf7c6 "${BATCH_STREAMER}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL}" \
  7b20e1ba259941ec5dc95dc91e107b82b50ff060d70508750e6577c7dd49ad8e "${META_JSON}" \
  add6ad3c45ab82ee1507f3417414bf22df3f6237e8accad5dc0cdb81ae9eda73 "${DATA_YAML}" \
  e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f "${ANNOTATIONS}" \
  e9d10a3031885d12b827ada0b78ba1be9ee0128e0fbf41b96eb0b47c718f1d26 "${PYTORCH_REPORT}" \
  2fae777a7c9b563e119eff34cc835273bc6312dc9b2738de51de338d9a2fe463 "${ORT_REPORT}" \
  3368870227bc67b9c6c9e1e4634f1603e749f425b323210bcd509f0a38819798 "${PRELIM_REPORT}" \
  9d91c0289697b9b7937fbe030bd45140912afdec33beeb1077ea5b8a830ddb8e "${REFERENCE_REPORT}" \
  | sha256sum --check --strict

test "$(stat -c %s "${TENSOR}")" = 24576000020
grep -qx "${TENSOR_SHA}  ${TENSOR}" "${PROJECT}/results/halo_accuracy/HC-COCO-VAL2017-FOUR-R1/preflight/tensor.sha256"
first_sha=$(dd if="${TENSOR}" bs=1 skip=20 count=4915200 status=none | sha256sum | cut -d' ' -f1)
test "${first_sha}" = 283aa059962794ce12f4ba803f31ee77823c43ce514b4837f2abc00bf8d2ae6c
test "$(git -C "${SRC}" rev-parse HEAD)" = 56775de50990ab7f16627efdcf5529b49541206f
test "$(git -C "${SRC}" diff --binary | sha256sum | cut -d' ' -f1)" = cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e

mkdir -p "${BUILD}" "${SMOKE}" "${FORMAL}/frozen_scripts/diagnostics" "${FORMAL}/common" "${FORMAL}/logs"
cp "${CPP}" "${MAKE_META}" "${COMPARE}" "${EVALUATE}" "${FORMAL}/frozen_scripts/"
cp "${MAKE_SUBSET}" "${DECODE_SAME_RAW}" "${FORMAL}/frozen_scripts/diagnostics/"
cp "${PROTOCOL}" "${FINALIZE}" "${R1_FAILURE}" "${FORMAL}/frozen_scripts/"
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

python3 "${MAKE_SUBSET}" --input "${TENSOR}" --output "${SMOKE}/coco20_tensors.bin" --limit 20
env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
    -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
    HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  timeout 900 taskset -c 0-7 "${BUILD}/halo_hc_cv44_coco_predict" \
    --param "${PARAM}" --bin "${MODEL}" --input-bin "${TENSOR}" \
    --meta-tsv "${FORMAL}/common/coco_val2017_5000.tsv" \
    --predictions "${SMOKE}/${ID}_smoke20_cpp_predictions.json" \
    --stats-json "${SMOKE}/${ID}_smoke20_cpp_stats.json" \
    --input-size 640 --threads 8 --packing 1 --warmup 10 --limit 20 \
    --conf 0.001 --iou 0.7 --topk 30000 --max-keep 300 \
    > "${SMOKE}/cpp.stdout.log" 2> "${SMOKE}/cpp.stderr.log"

env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
    -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
    HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  timeout 900 taskset -c 0-7 "${BATCH_STREAMER}" \
    --param "${PARAM}" --bin "${MODEL}" --input-bin "${SMOKE}/coco20_tensors.bin" \
    --output out0 --input-size 640 --threads 8 --packing 1 \
    > "${SMOKE}/coco20_out0.stream" 2> "${SMOKE}/batch_stream.stderr.log"

cd "${PROJECT}"
PYTHONPATH="${PROJECT}" python3 "${DECODE_SAME_RAW}" \
  --stream "${SMOKE}/coco20_out0.stream" --meta-json "${META_JSON}" \
  --output "${SMOKE}/${ID}_smoke20_python_same_raw_predictions.json" \
  --conf 0.001 --iou 0.7 --topk 30000 --max-det 300 \
  > "${SMOKE}/python_decoder.stdout.log" 2> "${SMOKE}/python_decoder.stderr.log"

python3 "${COMPARE}" \
  --candidate "${SMOKE}/${ID}_smoke20_cpp_predictions.json" \
  --reference "${SMOKE}/${ID}_smoke20_python_same_raw_predictions.json" \
  --meta-json "${META_JSON}" --limit 20 --score-atol 0.00001 --bbox-atol 0.001 \
  --output "${SMOKE}/${ID}_same_raw_comparison.json" \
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
  --output-json "${FORMAL}/raw_evaluator_report.json" \
  --output-csv "${FORMAL}/raw_evaluator_four_route.csv" \
  --output-md "${FORMAL}/raw_evaluator_report.md" \
  --map-min 0.374211065 --reference-atol 0.0002 \
  > "${FORMAL}/logs/evaluator.stdout.log" 2> "${FORMAL}/logs/evaluator.stderr.log"

python3 "${FINALIZE}" --raw-report "${FORMAL}/raw_evaluator_report.json" \
  --same-raw-comparison "${SMOKE}/${ID}_same_raw_comparison.json" \
  --r1-failure-report "${R1_FAILURE}" --batch-streamer "${BATCH_STREAMER}" \
  --output-json "${FORMAL}/report.json" \
  --output-csv "${FORMAL}/four_route_accuracy_summary.csv" \
  --output-md "${FORMAL}/report.md" \
  > "${FORMAL}/logs/finalizer.stdout.log" 2> "${FORMAL}/logs/finalizer.stderr.log"

gzip -n -9 -c "${FORMAL}/${ID}_predictions.json" > "${FORMAL}/${ID}_predictions.json.gz"
find "${SMOKE}" "${FORMAL}" -type f ! -name sha256sum.txt ! -name ACCURACY_COMPLETE -print0 | sort -z | xargs -0 sha256sum > "${FORMAL}/sha256sum.txt"
touch "${FORMAL}/ACCURACY_COMPLETE"
