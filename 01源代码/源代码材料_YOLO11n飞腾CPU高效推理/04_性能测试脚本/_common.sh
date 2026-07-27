#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

if [ ! -x "$PYTHON_BIN" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "No Python interpreter found. Set PYTHON_BIN=/path/to/python." >&2
    exit 2
  fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$ROOT/.ultralytics}"

mkdir -p \
  "$ROOT/results/raw_csv" \
  "$ROOT/results/json" \
  "$ROOT/results/logs" \
  "$ROOT/results/figures" \
  "$ROOT/results/env" \
  "$ROOT/results/ablation"

run_id() {
  date "+%Y%m%d_%H%M%S"
}

log_cmd() {
  echo "[$(date '+%F %T')] $*" >&2
}

