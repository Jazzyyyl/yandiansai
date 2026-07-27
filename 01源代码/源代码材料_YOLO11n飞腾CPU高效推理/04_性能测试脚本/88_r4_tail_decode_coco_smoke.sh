#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

LIMIT="${LIMIT:-20}"
IMGSZ="${IMGSZ:-640}"
CONF="${CONF:-0.001}"
export LIMIT IMGSZ CONF

bash "$ROOT/scripts/86_r4_tail_decode_coco_predict.sh"
bash "$ROOT/scripts/87_r4_tail_decode_coco_eval.sh"

