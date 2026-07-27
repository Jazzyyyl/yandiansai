#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUN_640="${RUN_640:-1}"
RUN_576="${RUN_576:-1}"
TAIL_WINDOW="${TAIL_WINDOW:-60}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tail-window) TAIL_WINDOW="$2"; shift 2 ;;
    --skip-640) RUN_640=0; shift ;;
    --skip-576) RUN_576=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$RUN_640" == "1" ]]; then
  log_cmd "R3 graph audit YOLO11n 640"
  "$PYTHON_BIN" "$ROOT/src/analysis/ncnn_graph_pattern_audit.py" \
    --param "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" \
    --input-size 640 \
    --timer-csv "results/raw_csv/ncnn_source_timers_yolo11n_640.csv" \
    --source-summary-json "results/json/ncnn_source_timers_yolo11n_640.json" \
    --tail-window "$TAIL_WINDOW" \
    --json "results/json/ncnn_graph_patterns_yolo11n_r3_640.json" \
    --conv-swish-csv "results/raw_csv/ncnn_conv_swish_patterns_r3_640.csv" \
    --layout-csv "results/raw_csv/ncnn_layout_tail_patterns_r3_640.csv" \
    --md "docs/report/ncnn_graph_pattern_audit_r3_640.md"
fi

if [[ "$RUN_576" == "1" ]]; then
  param_576="models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param"
  if [[ ! -f "$param_576" ]]; then
    log_cmd "skip 576 graph audit; missing $param_576"
  else
    log_cmd "R3 graph audit YOLO11n 576"
    "$PYTHON_BIN" "$ROOT/src/analysis/ncnn_graph_pattern_audit.py" \
      --param "$param_576" \
      --input-size 576 \
      --timer-csv "results/raw_csv/ncnn_source_timers_yolo11n_576.csv" \
      --source-summary-json "results/json/ncnn_source_timers_yolo11n_576.json" \
      --tail-window "$TAIL_WINDOW" \
      --json "results/json/ncnn_graph_patterns_yolo11n_r3_576.json" \
      --conv-swish-csv "results/raw_csv/ncnn_conv_swish_patterns_r3_576.csv" \
      --layout-csv "results/raw_csv/ncnn_layout_tail_patterns_r3_576.csv" \
      --md "docs/report/ncnn_graph_pattern_audit_r3_576.md"
  fi
fi

echo "R3 graph audit reports:"
echo "  docs/report/ncnn_graph_pattern_audit_r3_640.md"
echo "  docs/report/ncnn_graph_pattern_audit_r3_576.md"

