#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/graph_innovation_explorer.py" \
  --param "${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}" \
  --input-size "${IMGSZ:-640}" \
  --sizes "${SIZES:-640,576,512}" \
  --json "${GRAPH_JSON:-results/json/graph_innovation_yolo11n.json}" \
  --csv "${GRAPH_CSV:-results/raw_csv/graph_innovation_yolo11n.csv}" \
  --md "${GRAPH_MD:-docs/report/graph_innovation_exploration.md}"

