#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

GRAPH_JSON_640="${GRAPH_JSON_640:-results/json/ncnn_graph_patterns_yolo11n_r3_640.json}"
GRAPH_JSON_576="${GRAPH_JSON_576:-results/json/ncnn_graph_patterns_yolo11n_r3_576.json}"
BASELINE_JSON="${BASELINE_JSON:-results/json/r3_baseline_ncnn_matrix.json}"
OUT_JSON="${OUT_JSON:-results/json/r3_innovation_branch_report.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/r3_innovation_branch_report.csv}"
OUT_MD="${OUT_MD:-docs/report/r3_innovation_branch_execution.md}"

args=(--baseline-json "$BASELINE_JSON" --json "$OUT_JSON" --csv "$OUT_CSV" --md "$OUT_MD")
if [[ -f "$GRAPH_JSON_640" ]]; then
  args+=(--graph-json "$GRAPH_JSON_640")
fi
if [[ -f "$GRAPH_JSON_576" ]]; then
  args+=(--graph-json "$GRAPH_JSON_576")
fi

"$PYTHON_BIN" "$ROOT/src/analysis/r3_innovation_branch_report.py" "${args[@]}"

echo "R3 branch report: $OUT_MD"

