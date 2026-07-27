#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

STATS_JSON="${STATS_JSON:-results/json/silu_activation_stats_yolo11n_subset64.json}"
SAMPLES_NPZ="${SAMPLES_NPZ:-results/npy/silu_activation_samples_yolo11n_subset64.npz}"
OUT_JSON="${OUT_JSON:-results/json/fastsilu_approx_search.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/fastsilu_approx_search.csv}"
OUT_MD="${OUT_MD:-docs/report/fastsilu_approx_search.md}"
GATE_P99_ABS="${GATE_P99_ABS:-0.005}"
GATE_MAX_ABS="${GATE_MAX_ABS:-0.030}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stats-json) STATS_JSON="$2"; shift 2 ;;
    --samples-npz) SAMPLES_NPZ="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --gate-p99-abs) GATE_P99_ABS="$2"; shift 2 ;;
    --gate-max-abs) GATE_MAX_ABS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/search_fastsilu_approx.py" \
  --stats-json "$STATS_JSON" \
  --samples-npz "$SAMPLES_NPZ" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD" \
  --gate-p99-abs "$GATE_P99_ABS" \
  --gate-max-abs "$GATE_MAX_ABS"

echo "FastSiLU approximation search: $OUT_MD"

