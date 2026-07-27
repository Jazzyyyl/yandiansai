#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

CHECKPOINT="${CHECKPOINT:-}"
REGMAX="${REGMAX:-12}"
RP_RANGE="${RP_RANGE:-15}"
IMGSZ="${IMGSZ:-576}"
NAME="${NAME:-d3_drp_regmax${REGMAX}_rp${RP_RANGE}_img${IMGSZ}}"

if [ -z "$CHECKPOINT" ]; then
  echo "CHECKPOINT is required" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-/home/thtf/project_venv/.venv/bin/python}" \
bash "$ROOT/scripts/101_d3_validate_trained_regmax.sh" \
  --checkpoint "$CHECKPOINT" \
  --regmax "$REGMAX" \
  --rp-range "$RP_RANGE" \
  --imgsz "$IMGSZ" \
  --name "$NAME" \
  --warmup "${WARMUP:-2}" \
  --runs "${RUNS:-5}" \
  --val \
  --data "${DATA:-datasets/coco2017/coco_val2017_500.yaml}" \
  --batch "${BATCH:-1}" \
  --workers "${WORKERS:-0}" \
  --device "${DEVICE:-cpu}" \
  --csv "${CSV:-results/raw_csv/d3_drp_dfl_eval.csv}"

