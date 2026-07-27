#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DATA="${DATA:-$ROOT/datasets/coco2017/coco_val2017_500.yaml}"
SIZES="${SIZES:-640,576,512}"
CANDIDATES="${CANDIDATES:-yolo11n_ncnn_fp32}"
CSV="${CSV:-$ROOT/results/raw_csv/input_size_ladder.csv}"

IFS=',' read -r -a SIZE_LIST <<< "$SIZES"
for size in "${SIZE_LIST[@]}"; do
  size="$(echo "$size" | xargs)"
  [ -n "$size" ] || continue
  tag="coco_val2017_500_img${size}"
  log_cmd "validate input size $size on $DATA"
  DATA="$DATA" TAG="$tag" CSV="$CSV" IMGSZ="$size" RUN_GATE=0 \
    bash "$ROOT/scripts/24_validate_public_matrix.sh" \
      --data "$DATA" \
      --tag "$tag" \
      --csv "$CSV" \
      --imgsz "$size" \
      --candidates "$CANDIDATES" \
      --no-gate
done

"$PYTHON_BIN" "$ROOT/src/analysis/input_size_ladder_report.py" \
  --csv "$CSV" \
  --sizes "$SIZES" \
  --json "${INPUT_SIZE_JSON:-$ROOT/results/json/input_size_ladder_summary.json}" \
  --md "${INPUT_SIZE_MD:-$ROOT/docs/report/input_size_ladder_exploration.md}"

echo "input size ladder csv: $CSV"

