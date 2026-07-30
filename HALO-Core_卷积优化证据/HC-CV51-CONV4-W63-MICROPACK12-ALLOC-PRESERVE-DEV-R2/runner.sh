#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV51
R1=${PROJECT}/results/halo_conv/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1
RUN_ID=HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R2
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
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
grep -qx 'exit_code=1' "${R1}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1.status"
test -f "${R1}/correctness/PASS.txt"
test "$(find "${R1}/raw" -name 'seq*_*.json' | wc -l)" -eq 20
test "$(grep -c 'HC_CV46_CONV4_F63' "${R1}/phase/c1.stderr.log")" -eq 110
test "$(grep -c 'HC_CV46_CONV4_F63' "${R1}/phase/c3.stderr.log")" -eq 110

mkdir -p "${OUT}/raw" "${OUT}/phase" "${OUT}/correctness"
cp "${STAGE}/r2_zero_rerun_protocol.json" "${OUT}/protocol.json"
cp "${STAGE}/analyze_hc_cv51_r1.py" "${OUT}/analyze_hc_cv51_r2.py"
cp "${STAGE}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R2.sh" "${OUT}/runner.sh"
cp -a "${R1}/raw/." "${OUT}/raw/"
cp -a "${R1}/phase/." "${OUT}/phase/"
while IFS= read -r -d '' source_file; do
  relative=${source_file#"${R1}/correctness/"}
  mkdir -p "${OUT}/correctness/$(dirname "${relative}")"
  cp "${source_file}" "${OUT}/correctness/${relative}"
done < <(find "${R1}/correctness" -type f ! -name '*.bin' -print0)
find "${R1}/raw" "${R1}/phase" "${R1}/correctness" -type f ! -name '*.bin' -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/r1_source_inputs.sha256"

decision=$(python3 "${OUT}/analyze_hc_cv51_r2.py" --out-dir "${OUT}")
mv "${OUT}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-SCREEN-R1.json" \
  "${OUT}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-SCREEN-R2.json"
python3 - "${OUT}/HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-SCREEN-R2.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
x = json.loads(p.read_text())
x['experiment_id'] = 'HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R2'
x['reanalysis'] = {
    'type': 'zero_rerun_analyzer_repair',
    'source_experiment': 'HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1',
    'new_inference_runs': 0,
    'new_timing_samples': 0,
    'only_change': 'Python boolean true -> True',
}
p.write_text(json.dumps(x, indent=2) + '\n')
PY
{
  printf '# HC-CV51 allocation-preserved micro-pack12 R2\n\n'
  printf 'Decision: `%s`\n\n' "${decision}"
  printf 'Zero reruns and zero new timing samples; R1 remains INVALID. R2 only repairs the analyzer boolean literal.\n'
} > "${OUT}/README.md"
{
  printf 'experiment_id=%s\n' "${RUN_ID}"
  printf 'decision=%s\n' "${decision}"
  printf 'new_inference_runs=0\nnew_timing_samples=0\n'
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
} > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 \
  | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${RUN_ID}" "${decision}"
