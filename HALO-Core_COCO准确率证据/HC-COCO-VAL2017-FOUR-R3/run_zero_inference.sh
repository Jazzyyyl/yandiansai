#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ID=HC-COCO-VAL2017-FOUR-R3
STAGE=${PROJECT}/scripts/experiments/${ID}
R2_STAGE=${PROJECT}/scripts/experiments/HC-COCO-VAL2017-FOUR-R2
R2_ROOT=${PROJECT}/results/halo_accuracy/HC-COCO-VAL2017-FOUR-R2
ROOT=${PROJECT}/results/halo_accuracy/${ID}
FORMAL=${ROOT}/formal
STATUS=${ROOT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

ANALYZER=${STAGE}/reanalyze_r2_zero_inference.py
PROTOCOL=${STAGE}/protocol.posthoc_zero_inference.json
R2_RAW=${R2_ROOT}/formal/raw_evaluator_report.json
R2_SAME_RAW=${R2_ROOT}/smoke/HC-COCO-VAL2017-FOUR-R2_same_raw_comparison.json
R2_FAILURE=${R2_STAGE}/formal_gate_failure_report.json
R2_PROTOCOL=${R2_STAGE}/protocol.preregistered.json
FP32_REPORT=${PROJECT}/results/halo_conv/HC-CV12-QAT/HC-CV12-QAT-CPU-FP32-FULLVAL-R1.json

on_exit() {
  code=$?
  trap - EXIT
  mkdir -p "${ROOT}"
  {
    printf 'experiment_id=%s\n' "${ID}"
    printf 'exit_code=%s\n' "${code}"
    printf 'new_inference_runs=0\n'
    printf 'new_coco_evaluations=0\n'
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

for path in "${ANALYZER}" "${PROTOCOL}" "${R2_RAW}" "${R2_SAME_RAW}" \
            "${R2_FAILURE}" "${R2_PROTOCOL}" "${FP32_REPORT}"; do
  test -f "${path}" || { printf 'missing required path: %s\n' "${path}" >&2; exit 2; }
done
test ! -e "${ROOT}" || exit 3

printf '%s  %s\n' \
  94bb3801c7923cf42b421bbd044911f02de35a68319a67d36bb4abb2a89f0305 "${ANALYZER}" \
  50f29be49c61439ec32f6f6f6e4ff55fc565f8ad57f5d468a62dace12d314854 "${PROTOCOL}" \
  1226a2e2cc6a4a6a713c46fc5b3c76904da6c38fa4fe55ef093d3e896c6e40cf "${R2_RAW}" \
  1f5c9f30889299554c52669aa1710856da3cdcc2fe24b5ea25d8796b8036e8da "${R2_SAME_RAW}" \
  84b7a6717e55b503b3a6748be1e1716466a5f05a61e26d40fa424d544042a06c "${R2_FAILURE}" \
  95fc5b27139313b6440ab0da35ef1ca2583a1aac62a0e20a615287493fb68d11 "${R2_PROTOCOL}" \
  4a0ad24396d16f5e88ceabe2ae64894c8e68ef519a30db3f114821f96a71ab7e "${FP32_REPORT}" \
  | sha256sum --check --strict

mkdir -p "${FORMAL}/immutable_inputs" "${FORMAL}/logs"
cp "${ANALYZER}" "${PROTOCOL}" "${FORMAL}/"
cp "${R2_RAW}" "${R2_SAME_RAW}" "${R2_FAILURE}" "${R2_PROTOCOL}" "${FP32_REPORT}" \
  "${FORMAL}/immutable_inputs/"

python3 "${ANALYZER}" \
  --r2-raw-report "${R2_RAW}" \
  --r2-same-raw-comparison "${R2_SAME_RAW}" \
  --r2-failure-report "${R2_FAILURE}" \
  --r2-protocol "${R2_PROTOCOL}" \
  --fp32-report "${FP32_REPORT}" \
  --protocol "${PROTOCOL}" \
  --output-json "${FORMAL}/report.json" \
  --output-csv "${FORMAL}/four_route_accuracy_summary.csv" \
  --output-md "${FORMAL}/report.md" \
  > "${FORMAL}/logs/reanalysis.stdout.log" \
  2> "${FORMAL}/logs/reanalysis.stderr.log"

python3 - "${FORMAL}/report.json" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["status"] == "PASS"
assert report["new_inference_runs"] == 0
assert report["new_coco_evaluations"] == 0
assert abs(report["current_final_metrics"]["map50_95"] - 0.37743136079164386) < 1e-15
assert all(report["gates"].values())
PY

find "${FORMAL}" -type f ! -name sha256sum.txt ! -name ACCURACY_DECISION_COMPLETE -print0 \
  | sort -z | xargs -0 sha256sum > "${FORMAL}/sha256sum.txt"
touch "${FORMAL}/ACCURACY_DECISION_COMPLETE"
