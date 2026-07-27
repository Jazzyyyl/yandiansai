#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

MANIFEST="${MANIFEST:-results/json/d3_arch_variants_manifest.json}"
RUNNER="${RUNNER:-build/ncnn_runner/ncnn_infer_bench}"
OUTPUT_ROOT="${OUTPUT_ROOT:-models/ncnn/d3}"
IMGSZ_LIST="${IMGSZ_LIST:-640,576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
MAX_VARIANTS="${MAX_VARIANTS:-0}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"
BASELINE_JSON="${BASELINE_JSON:-results/json/d3_baseline_freeze.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_arch_latency_probe.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_arch_latency_probe.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_arch_latency_probe.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --imgsz-list) IMGSZ_LIST="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --max-variants) MAX_VARIANTS="$2"; shift 2 ;;
    --force-export) FORCE_EXPORT=1; shift ;;
    --baseline-json) BASELINE_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner for D3 latency probe"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

args=(
  --manifest "$MANIFEST"
  --runner "$RUNNER"
  --output-root "$OUTPUT_ROOT"
  --imgsz-list "$IMGSZ_LIST"
  --threads "$THREADS"
  --packing "$PACKING"
  --warmup "$WARMUP"
  --runs "$RUNS"
  --max-variants "$MAX_VARIANTS"
  --baseline-json "$BASELINE_JSON"
  --json "$OUT_JSON"
  --csv "$OUT_CSV"
  --md "$OUT_MD"
)
if [[ "$FORCE_EXPORT" == "1" ]]; then
  args+=(--force-export)
fi

log_cmd "export D3 variants and run no-training latency probes"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_export_latency_probe.py" "${args[@]}"

echo "D3 arch latency json: $OUT_JSON"
echo "D3 arch latency csv: $OUT_CSV"
echo "D3 arch latency md: $OUT_MD"

