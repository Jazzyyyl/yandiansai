#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

REGMAX_LIST="${REGMAX_LIST:-4,8}"
IMGSZ_LIST="${IMGSZ_LIST:-576}"
DATA="${DATA:-coco8.yaml}"
EPOCHS="${EPOCHS:-1}"
BATCH="${BATCH:-1}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-20260610}"
ARCH_DIR="${ARCH_DIR:-models/arch/d3}"
PROJECT="${PROJECT:-outputs/d3_regmax_t0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-models/ncnn/d3_regmax_t0}"
RUNNER="${RUNNER:-build/ncnn_runner/ncnn_infer_bench}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
OUT_JSON="${OUT_JSON:-results/json/d3_regmax_train_smoke.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_regmax_train_smoke.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_regmax_train_smoke.md}"
KEEP_RUNS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --regmax-list) REGMAX_LIST="$2"; shift 2 ;;
    --imgsz-list) IMGSZ_LIST="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --arch-dir) ARCH_DIR="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    --keep-runs) KEEP_RUNS=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build native NCNN runner for D3 regmax training smoke"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run D3 RegMax T0 training/export smoke"
args=(
  "$ROOT/src/analysis/d3_regmax_train_smoke.py"
  --regmax-list "$REGMAX_LIST"
  --imgsz-list "$IMGSZ_LIST"
  --data "$DATA"
  --epochs "$EPOCHS"
  --batch "$BATCH"
  --workers "$WORKERS"
  --device "$DEVICE"
  --seed "$SEED"
  --arch-dir "$ARCH_DIR"
  --project "$PROJECT"
  --output-root "$OUTPUT_ROOT"
  --runner "$RUNNER"
  --threads "$THREADS"
  --packing "$PACKING"
  --warmup "$WARMUP"
  --runs "$RUNS"
  --json "$OUT_JSON"
  --csv "$OUT_CSV"
  --md "$OUT_MD"
)
if [ "$KEEP_RUNS" = "1" ]; then
  args+=(--keep-runs)
fi

"$PYTHON_BIN" "${args[@]}"

echo "D3 regmax training smoke json: $OUT_JSON"
echo "D3 regmax training smoke csv: $OUT_CSV"
echo "D3 regmax training smoke md: $OUT_MD"

