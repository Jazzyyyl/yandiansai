#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PRESETS_CSV="${PRESETS_CSV:-n64_top1,n84_top1,n128_top1,k64_m64k128_top1,n100_plus_k64}"
APPLY_OUTPUT="${APPLY_OUTPUT:-1}"
APPLY_BLOCKED="${APPLY_BLOCKED:-1}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
BUILD="${BUILD:-1}"

IFS=',' read -r -a PRESETS <<< "$PRESETS_CSV"

for preset in "${PRESETS[@]}"; do
  preset="$(echo "$preset" | xargs)"
  [[ -n "$preset" ]] || continue
  variant="gemm_${preset}"
  if [[ "$APPLY_OUTPUT" == "1" ]]; then
    variant="gemm_${preset}_output"
  fi

  echo "=== Winograd GEMM/cache tile sweep: preset=$preset variant=$variant ==="
  if [[ "$APPLY_OUTPUT" == "1" ]]; then
    VARIANT="$variant" \
    APPLY_BLOCKED="$APPLY_BLOCKED" \
    APPLY_TILE=1 \
    PRESET="$preset" \
    WARMUP="$WARMUP" \
    RUNS="$RUNS" \
    BUILD="$BUILD" \
    bash "$ROOT/scripts/206_run_ncnn_winograd_output_fastpath_gate.sh"
  else
    PRESET="$preset" \
    WARMUP="$WARMUP" \
    RUNS="$RUNS" \
    BUILD="$BUILD" \
    bash "$ROOT/scripts/204_run_ncnn_winograd_combo_gate.sh"
  fi
done

