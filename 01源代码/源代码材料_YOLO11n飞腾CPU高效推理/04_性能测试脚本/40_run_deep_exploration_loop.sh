#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

log_cmd "E2 graph innovation exploration"
bash "$ROOT/scripts/36_explore_graph_innovations.sh"

log_cmd "E3 candidate pruning benchmark"
bash "$ROOT/scripts/37_benchmark_candidate_pruning.sh"

if [ "${RUN_INPUT_SIZE:-0}" = "1" ]; then
  log_cmd "E4 input size ladder validation"
  bash "$ROOT/scripts/38_run_input_size_ladder.sh"
else
  log_cmd "skip input size ladder validation; set RUN_INPUT_SIZE=1 to enable"
fi

log_cmd "E5 unified core innovation comparison"
bash "$ROOT/scripts/39_make_core_innovation_comparison.sh"

echo "core innovation comparison: $ROOT/docs/report/core_innovation_comparison.md"

