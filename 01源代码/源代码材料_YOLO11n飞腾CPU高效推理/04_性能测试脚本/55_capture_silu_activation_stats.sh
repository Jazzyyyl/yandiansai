#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

MODEL="${MODEL:-models/raw/yolo11n.pt}"
DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
IMGSZ="${IMGSZ:-640}"
LIMIT="${LIMIT:-64}"
THREADS="${THREADS:-8}"
OUT_JSON="${OUT_JSON:-results/json/silu_activation_stats_yolo11n_subset64.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/silu_activation_stats_yolo11n_subset64.csv}"
OUT_MD="${OUT_MD:-docs/report/fastsilu_activation_distribution.md}"
SAMPLES_NPZ="${SAMPLES_NPZ:-results/npy/silu_activation_samples_yolo11n_subset64.npz}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --samples-npz) SAMPLES_NPZ="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

"$PYTHON_BIN" "$ROOT/src/analysis/capture_silu_activation_stats.py" \
  --model "$MODEL" \
  --data "$DATA" \
  --imgsz "$IMGSZ" \
  --limit "$LIMIT" \
  --threads "$THREADS" \
  --samples-npz "$SAMPLES_NPZ" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "FastSiLU activation distribution: $OUT_MD"

