#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

CHECKPOINT="${CHECKPOINT:-models/raw/d3_trained_regmax/d3_regmax4_img576_e1_gpu_best.pt}"
REGMAX="${REGMAX:-4}"
RP_RANGE="${RP_RANGE:-0}"
DFL_CENTERS="${DFL_CENTERS:-}"
IMGSZ="${IMGSZ:-576}"
NAME="${NAME:-d3_regmax4_img576_e1_gpu_best}"
OUTPUT_ROOT="${OUTPUT_ROOT:-models/ncnn/d3_trained_regmax}"
RUNNER="${RUNNER:-build/ncnn_runner/ncnn_infer_bench}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
RUNS="${RUNS:-5}"
RUN_VAL="${RUN_VAL:-0}"
DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
BATCH="${BATCH:-1}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
PROJECT="${PROJECT:-results/val_runs/d3_trained_regmax}"
OUT_JSON="${OUT_JSON:-results/json/d3_regmax_trained_eval_${NAME}.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_regmax_trained_eval.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_regmax_trained_eval_${NAME}.md}"
JSON_SET=0
MD_SET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --regmax) REGMAX="$2"; shift 2 ;;
    --rp-range) RP_RANGE="$2"; shift 2 ;;
    --dfl-centers) DFL_CENTERS="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --val) RUN_VAL=1; shift ;;
    --data) DATA="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; JSON_SET=1; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; MD_SET=1; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ "$JSON_SET" = "0" ]; then
  OUT_JSON="results/json/d3_regmax_trained_eval_${NAME}.json"
fi
if [ "$MD_SET" = "0" ]; then
  OUT_MD="docs/report/d3_regmax_trained_eval_${NAME}.md"
fi

if [ ! -f "$CHECKPOINT" ]; then
  echo "checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi

log_cmd "patch Ultralytics Detect.reg_max as env-configurable"
"$PYTHON_BIN" "$ROOT/src/training/d3_patch_ultralytics_regmax.py" \
  --json "$ROOT/results/json/d3_ultralytics_regmax_patch_phytium.json"

export YOLO_DFL_REG_MAX="$REGMAX"
if { [ "$RP_RANGE" != "0" ] && [ "$RP_RANGE" != "0.0" ]; } || [ -n "$DFL_CENTERS" ]; then
  log_cmd "patch Ultralytics DFL as range-preserving"
  "$PYTHON_BIN" "$ROOT/src/training/d3_patch_range_preserving_dfl.py" \
    --json "$ROOT/results/json/d3_ultralytics_rpdfl_patch_phytium.json"
fi

if [ "$RP_RANGE" != "0" ] && [ "$RP_RANGE" != "0.0" ]; then
  export YOLO_DFL_RP_RANGE="$RP_RANGE"
else
  unset YOLO_DFL_RP_RANGE || true
fi
if [ -n "$DFL_CENTERS" ]; then
  export YOLO_DFL_CENTERS="$DFL_CENTERS"
else
  unset YOLO_DFL_CENTERS || true
fi

log_cmd "build native NCNN runner"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

args=(
  "$ROOT/src/analysis/d3_trained_regmax_eval.py"
  --checkpoint "$CHECKPOINT"
  --regmax "$REGMAX"
  --rp-range "$RP_RANGE"
  --dfl-centers "$DFL_CENTERS"
  --imgsz "$IMGSZ"
  --name "$NAME"
  --output-root "$OUTPUT_ROOT"
  --runner "$RUNNER"
  --threads "$THREADS"
  --packing "$PACKING"
  --warmup "$WARMUP"
  --runs "$RUNS"
  --data "$DATA"
  --batch "$BATCH"
  --workers "$WORKERS"
  --device "$DEVICE"
  --project "$PROJECT"
  --json "$OUT_JSON"
  --csv "$OUT_CSV"
  --md "$OUT_MD"
)

if [ "$RUN_VAL" = "1" ]; then
  args+=(--val)
fi

log_cmd "evaluate trained RegMax checkpoint"
"$PYTHON_BIN" "${args[@]}"

echo "D3 trained RegMax eval json: $OUT_JSON"
echo "D3 trained RegMax eval csv: $OUT_CSV"
echo "D3 trained RegMax eval md: $OUT_MD"

