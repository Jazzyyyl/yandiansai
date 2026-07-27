#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

CANDIDATE_BIN="${CANDIDATE_BIN:-results/ablation/real_nms_candidates.bin}"
CANDIDATE_JSON="${CANDIDATE_JSON:-results/json/real_nms_candidates.json}"

if [ "${FORCE_DUMP:-0}" = "1" ] || [ ! -f "$CANDIDATE_BIN" ]; then
  log_cmd "dump real YOLO candidates for candidate-pruning experiment"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_real_nms_candidates.py" \
    --model "${MODEL:-models/onnx/yolo11n_640.onnx}" \
    --image-list "${IMAGE_LIST:-datasets/coco2017/subsets/val2017_500.txt}" \
    --image-glob "${IMAGE_GLOB:-datasets/coco2017/images/val2017/*.jpg}" \
    --limit "${LIMIT:-50}" \
    --imgsz "${IMGSZ:-640}" \
    --threads "${THREADS:-8}" \
    --conf "${CONF:-0.001}" \
    --topk "${TOPK:-1200}" \
    --out-bin "$CANDIDATE_BIN" \
    --json "$CANDIDATE_JSON"
fi

"$PYTHON_BIN" "$ROOT/src/analysis/candidate_pruning_experiment.py" \
  --candidate-bin "$CANDIDATE_BIN" \
  --candidate-json "$CANDIDATE_JSON" \
  --iou "${IOU:-0.45}" \
  --max-keep "${MAX_KEEP:-300}" \
  --runs "${RUNS:-50}" \
  --json "${PRUNING_JSON:-results/json/candidate_pruning_experiment.json}" \
  --csv "${PRUNING_CSV:-results/raw_csv/candidate_pruning_experiment.csv}" \
  --md "${PRUNING_MD:-docs/report/candidate_pruning_exploration.md}"

