#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 OUT_PREFIX REPEAT COMMAND [ARG ...]" >&2
  exit 2
fi

out_prefix=$1
repeat=$2
shift 2
mkdir -p "$(dirname "$out_prefix")"

events="cycles,instructions,branches,branch-misses,cache-references,cache-misses,context-switches,cpu-migrations,page-faults"
if command -v perf >/dev/null 2>&1 && perf stat -e task-clock true >/dev/null 2>&1; then
  perf stat -x, -r "$repeat" -e "$events" -o "${out_prefix}.perf.csv" -- "$@"
  printf '{"collector":"perf_stat","status":"PASS","events":"%s"}\n' "$events" > "${out_prefix}.collector.json"
else
  # Preserve the platform restriction instead of fabricating PMU data. GNU time
  # still provides CPU time, page faults, context switches and peak RSS.
  : > "${out_prefix}.time-v.log"
  for _ in $(seq 1 "$repeat"); do
    /usr/bin/time -v -a -o "${out_prefix}.time-v.log" "$@"
  done
  paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || printf unknown)
  printf '{"collector":"gnu_time_v","status":"PERF_UNAVAILABLE","perf_event_paranoid":"%s"}\n' "$paranoid" > "${out_prefix}.collector.json"
fi

