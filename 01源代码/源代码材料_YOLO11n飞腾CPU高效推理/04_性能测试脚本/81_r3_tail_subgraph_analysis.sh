#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

log_cmd "tail subgraph analysis 640"
"$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_subgraph_analysis.py" \
  --param "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" \
  --input-size 640 \
  --json "results/json/r3_tail_subgraph_yolo11n_640.json" \
  --csv "results/raw_csv/r3_tail_subgraph_yolo11n_640.csv" \
  --md "docs/report/r3_tail_subgraph_analysis_640.md"

param_576="models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param"
if [[ -f "$param_576" ]]; then
  log_cmd "tail subgraph analysis 576"
  "$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_subgraph_analysis.py" \
    --param "$param_576" \
    --input-size 576 \
    --json "results/json/r3_tail_subgraph_yolo11n_576.json" \
    --csv "results/raw_csv/r3_tail_subgraph_yolo11n_576.csv" \
    --md "docs/report/r3_tail_subgraph_analysis_576.md"
else
  log_cmd "skip 576 tail subgraph; missing $param_576"
fi

echo "tail subgraph reports:"
echo "  docs/report/r3_tail_subgraph_analysis_640.md"
echo "  docs/report/r3_tail_subgraph_analysis_576.md"

