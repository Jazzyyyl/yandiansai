#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

OUT="${OUT:-$ROOT/results/logs/perf_$(run_id).log}"
if ! command -v perf >/dev/null 2>&1; then
  echo "perf is not installed." >&2
  exit 2
fi

perf stat \
  -e cycles,instructions,cache-references,cache-misses,context-switches,cpu-migrations \
  -o "$OUT" \
  "$@"

echo "perf log: $OUT"

