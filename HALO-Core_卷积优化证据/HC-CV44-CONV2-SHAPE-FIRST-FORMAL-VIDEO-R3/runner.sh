#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
ID=HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3
R1=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1
FIXED=${PROJECT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/HC-CV44-CONV2-FIXED100-R1.json
OUT=${PROJECT}/results/halo_conv/${ID}
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV44
R1_RUNNER=${STAGE}/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1.sh
STATUS=${OUT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

on_exit() {
  code=$?
  mkdir -p "${OUT}"
  {
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'new_video_runs=0\nnew_timing_samples=0\n'
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

test ! -e "${OUT}" || exit 3
test -f "${R1}/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1.report.json"
test -f "${FIXED}"
test -f "${R1_RUNNER}"
mkdir -p "${PROJECT}/results/halo_conv"
python3 "${STAGE}/reanalyze_hc_cv44_video_r3.py" --r1 "${R1}" --fixed100 "${FIXED}" --r1-runner "${R1_RUNNER}" --out "${OUT}"
cp "${STAGE}/protocol_video_r3.json" "${OUT}/protocol.json"
cp "${STAGE}/reanalyze_hc_cv44_video_r3.py" "${OUT}/reanalyze_hc_cv44_video_r3.py"
cp "${STAGE}/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3.sh" "${OUT}/runner.sh"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
cat "${OUT}/README.md"
