#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

"$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_decode_final_report.py" \
  --benchmark-csv "results/raw_csv/r3_tail_decode_fast_benchmark.csv" \
  --tail-blob-csv "results/raw_csv/r3_tail_blob_dump_summary.csv" \
  --subgraph-640 "results/json/r3_tail_subgraph_yolo11n_640.json" \
  --subgraph-576 "results/json/r3_tail_subgraph_yolo11n_576.json" \
  --json "results/json/r3_tail_decode_layout_fusion_summary.json" \
  --md "docs/report/final_tail_decode_layout_fusion.md"

echo "tail decode final report: docs/report/final_tail_decode_layout_fusion.md"

