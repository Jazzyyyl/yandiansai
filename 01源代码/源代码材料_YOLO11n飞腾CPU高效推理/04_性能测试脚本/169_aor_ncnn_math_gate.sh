#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RAW_JSON="${RAW_JSON:-results/json/aor_ncnn_mathbench_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/aor_ncnn_mathbench_gate.json}"
CSV="${CSV:-results/raw_csv/aor_ncnn_mathbench_gate.csv}"
MD="${MD:-docs/report/aor_ncnn_mathbench_gate.md}"
RUNS="${RUNS:-80}"
WARMUP="${WARMUP:-10}"
N="${N:-262144}"
ROWS="${ROWS:-32768}"
SOFTMAX80_ROWS="${SOFTMAX80_ROWS:-8192}"

if [[ -f "env/aor_math.env" ]]; then
  # shellcheck disable=SC1091
  source "env/aor_math.env"
fi

if [[ "${BUILD_AOR:-1}" == "1" ]]; then
  bash "$ROOT/scripts/168_build_aor_math.sh"
  if [[ -f "env/aor_math.env" ]]; then
    # shellcheck disable=SC1091
    source "env/aor_math.env"
  fi
fi

log_cmd "build native NCNN runners with optional official AOR mathlib"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

if [[ ! -x "$ROOT/build/ncnn_runner/aor_ncnn_mathbench" ]]; then
  echo "aor_ncnn_mathbench binary not found after build" >&2
  exit 3
fi

log_cmd "run AOR official vector math vs NCNN neon_mathfun microbench"
PHYTIUM_AOR_N="$N" \
PHYTIUM_AOR_ROWS="$ROWS" \
PHYTIUM_AOR_SOFTMAX80_ROWS="$SOFTMAX80_ROWS" \
PHYTIUM_AOR_WARMUP="$WARMUP" \
PHYTIUM_AOR_RUNS="$RUNS" \
"$ROOT/build/ncnn_runner/aor_ncnn_mathbench" > "$RAW_JSON"

"$PYTHON_BIN" "$ROOT/src/analysis/aor_ncnn_mathbench_report.py" \
  --json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "AOR vs NCNN fast-math gate: $MD"

