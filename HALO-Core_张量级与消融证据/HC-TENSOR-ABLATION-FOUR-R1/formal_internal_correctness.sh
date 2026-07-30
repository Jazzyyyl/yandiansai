#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ROOT=${PROJECT}/results/halo_tensor/HC-TENSOR-ABLATION-FOUR-R1
OUT=${ROOT}/formal/internal_runtime_output_hashes.csv
AUDIT=${ROOT}/formal/internal_runtime_output_hashes.audit.json
INPUT=${ROOT}/formal/shared_tensor_96.bin
PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
MODEL=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin

PRELIM=${ROOT}/smoke/bin/ncnn_batch_output_stream_preliminary
HC24=${PROJECT}/results/halo_conv/HC-CV24-BATCH-CORRECTNESS-R1/bin/ncnn_batch_output_stream_final
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/bin/ncnn_batch_output_stream_hc_cv32
HC40=${PROJECT}/results/halo_conv/HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-DEV-R1/bin/ncnn_batch_output_stream_hc_cv39
HC44=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/final/ncnn_batch_output_stream_hc_cv44

for path in "${INPUT}" "${PARAM}" "${MODEL}" "${PRELIM}" "${HC24}" "${HC32}" "${HC40}" "${HC44}"; do
  test -f "${path}"
done
test ! -e "${OUT}"
test ! -e "${AUDIT}"
printf 'route,output,sha256\n' > "${OUT}"

stream_hash() {
  local route=$1 output=$2 binary conv7=0 conv2=0
  case "${route}" in
    preliminary_runtime_final_model) binary=${PRELIM} ;;
    hc24_parent) binary=${HC24} ;;
    hc32_conv1) binary=${HC32} ;;
    hc40_control) binary=${HC40} ;;
    hc40_conv7_on) binary=${HC40}; conv7=1 ;;
    hc44_control) binary=${HC44}; conv7=1 ;;
    hc44_final) binary=${HC44}; conv7=1; conv2=1 ;;
    *) return 2 ;;
  esac
  local digest
  digest=$(
    env HC_CV39_CONV7_SPARSE_PAD="${conv7}" HC_CV44_CONV2_OUTLINED="${conv2}" \
      OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
      timeout 600 taskset -c 0-7 "${binary}" \
        --param "${PARAM}" --bin "${MODEL}" --input-bin "${INPUT}" \
        --output "${output}" --input-size 640 --threads 8 --packing 1 \
      | sha256sum | cut -d' ' -f1
  )
  printf '%s,%s,%s\n' "${route}" "${output}" "${digest}" | tee -a "${OUT}"
}

for output in 20 21 out0; do
  for route in preliminary_runtime_final_model hc24_parent hc32_conv1 hc40_control hc40_conv7_on hc44_control hc44_final; do
    stream_hash "${route}" "${output}"
  done
done

python3 - "${OUT}" "${AUDIT}" <<'PY'
import csv, json, pathlib, sys
source, output = map(pathlib.Path, sys.argv[1:])
rows = list(csv.DictReader(source.open()))
by_output = {}
for row in rows:
    by_output.setdefault(row['output'], {})[row['route']] = row['sha256']
audits = {}
expected = ['hc32_conv1', 'hc40_control', 'hc40_conv7_on', 'hc44_control', 'hc44_final']
for name, values in by_output.items():
    reference = values['hc24_parent']
    audits[name] = {
        'reference_route': 'hc24_parent',
        'reference_sha256': reference,
        'matches_reference': {route: digest == reference for route, digest in values.items()},
    }
passed = len(audits) == 3 and all(audits[name]['matches_reference'][route] for name in audits for route in expected)
probe = {name: audits[name]['matches_reference']['preliminary_runtime_final_model'] for name in audits}
report = {
    'schema_version': 1,
    'input_count': 96,
    'registered_outputs': ['20', '21', 'out0'],
    'expected_exact_routes': expected,
    'preliminary_runtime_final_model_is_compatibility_probe_only': True,
    'preliminary_probe_matches_hc24': probe,
    'preliminary_probe_compatible_at_final_out0': bool(probe.get('out0', False)),
    'audits': audits,
    'accepted_runtime_chain_byte_identical': passed,
}
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'accepted_runtime_chain_byte_identical': passed,
                  'preliminary_probe_matches_hc24': probe}, sort_keys=True))
raise SystemExit(0 if passed else 1)
PY
