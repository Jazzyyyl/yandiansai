#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NAME="${NAME:-r10_train_like_kdv3_staged_m2k_s5s5ft20}"
EXPORT_NAME="${EXPORT_NAME:-${NAME}_img576}"
PREFIX="${PREFIX:-d3_kdv3_${NAME}}"
PARAM="${PARAM:-models/ncnn/d3/${EXPORT_NAME}_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/${EXPORT_NAME}_ncnn_model/model.ncnn.bin}"
CENTERS="${CENTERS:-0 1 2 3 4 5 6 7 10 15}"
REGMAX="${REGMAX:-10}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
MAX_FRAMES="${MAX_FRAMES:-100}"
VIDEO="${VIDEO:-videos/input/contest_desc_demo_150.mp4}"
RUN_FINAL_GATE="${RUN_FINAL_GATE:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --export-name) EXPORT_NAME="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --centers) CENTERS="$2"; shift 2 ;;
    --regmax) REGMAX="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --video) VIDEO="$2"; shift 2 ;;
    --skip-final-gate) RUN_FINAL_GATE="0"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "$PARAM" ]]; then
  echo "missing NCNN param: $PARAM" >&2
  exit 2
fi
if [[ ! -f "$BIN" ]]; then
  echo "missing NCNN bin: $BIN" >&2
  exit 2
fi

log_cmd "KDv3 Phytium deploy gate for $NAME"
bash "$ROOT/scripts/125_d3_centeraware_phytium_gate.sh" \
  --param "$PARAM" \
  --bin "$BIN" \
  --centers "$CENTERS" \
  --regmax "$REGMAX" \
  --prefix "$PREFIX" \
  --imgsz "$IMGSZ" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --max-frames "$MAX_FRAMES" \
  --video "$VIDEO"

if [[ "$RUN_FINAL_GATE" == "1" ]]; then
  log_cmd "KDv3 final gate with Phytium deploy evidence"
  "$PYTHON_BIN" "$ROOT/src/analysis/d3_kdv3_final_gate.py" \
    --candidate-name "$NAME" \
    --candidate-coco1000-json "results/json/d3_goal_val_${NAME}_coco1000.json" \
    --candidate-full-json "results/json/d3_goal_val_${NAME}_cocofull.json" \
    --diagnosis-json "results/json/d3_goal_coco1000_${NAME}_ap90_diagnosis.json" \
    --candidate-diagnosis-name "$NAME" \
    --tensor-json "results/json/${PREFIX}_tail301_tensor_e2e.json" \
    --video-json "results/json/${PREFIX}_tail301_video_e2e_100f.json" \
    --consistency-json "results/json/${PREFIX}_tail301_consistency.json" \
    --json "results/json/d3_kdv3_final_gate_${NAME}_with_deploy.json" \
    --md "docs/report/d3_kdv3_final_gate_${NAME}_with_deploy.md" \
    --csv "results/raw_csv/d3_kdv3_final_gate.csv"
fi

echo "KDv3 Phytium deploy gate complete: $PREFIX"

