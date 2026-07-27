#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DIAG_JSON="${DIAG_JSON:-results/json/winograd_full_conv_diagnosis.json}"
PROFILE_JSON="${PROFILE_JSON:-results/json/ncnn_winograd_inputsplit_profile.json}"
OUT_JSON="${OUT_JSON:-results/json/winograd_full_branch_plan.json}"
CANDIDATE_CSV="${CANDIDATE_CSV:-results/raw_csv/winograd_full_branch_candidates.csv}"
SCENARIO_CSV="${SCENARIO_CSV:-results/raw_csv/winograd_full_branch_scenarios.csv}"
MD="${MD:-docs/report/winograd_full_branch_plan.md}"

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$CANDIDATE_CSV")" "$(dirname "$SCENARIO_CSV")" "$(dirname "$MD")"

if [[ ! -f "$DIAG_JSON" ]]; then
  log_cmd "generate Winograd full-conv diagnosis"
  "$PYTHON_BIN" "$ROOT/src/analysis/winograd_full_conv_diagnosis.py" \
    --out-json "$DIAG_JSON"
fi

if [[ ! -f "$PROFILE_JSON" ]]; then
  echo "missing Winograd phase profile: $PROFILE_JSON" >&2
  echo "run scripts/190_run_ncnn_winograd_phase_profile.sh first" >&2
  exit 2
fi

log_cmd "generate Winograd full-branch execution plan"
"$PYTHON_BIN" "$ROOT/src/analysis/winograd_full_branch_plan.py" \
  --diagnosis-json "$DIAG_JSON" \
  --profile-json "$PROFILE_JSON" \
  --out-json "$OUT_JSON" \
  --candidate-csv "$CANDIDATE_CSV" \
  --scenario-csv "$SCENARIO_CSV" \
  --md "$MD"

echo "winograd full-branch plan: $MD"

