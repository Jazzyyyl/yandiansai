#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

DATA="${DATA:-datasets/coco2017/coco_val2017_500.yaml}"
TAG="${TAG:-coco_val2017_500}"
LIMIT="${LIMIT:-0}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.70}"
DEVICE="${DEVICE:-cpu}"
REUSE_CACHE="${REUSE_CACHE:-0}"

P640_MODEL="${P640_MODEL:-models/ncnn/yolo11n_ultralytics_ncnn_model}"
P576_MODEL="${P576_MODEL:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model}"
P512_MODEL="${P512_MODEL:-models/ncnn/size_specific/yolo11n_512_ultralytics_ncnn_model}"

P640_MS="${P640_MS:-36.948}"
P576_MS="${P576_MS:-28.681}"
P512_MS="${P512_MS:-21.619}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --reuse-cache) REUSE_CACHE=1; shift ;;
    --p640-model) P640_MODEL="$2"; shift 2 ;;
    --p576-model) P576_MODEL="$2"; shift 2 ;;
    --p512-model) P512_MODEL="$2"; shift 2 ;;
    --p640-ms) P640_MS="$2"; shift 2 ;;
    --p576-ms) P576_MS="$2"; shift 2 ;;
    --p512-ms) P512_MS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

for model in "$P640_MODEL" "$P576_MODEL" "$P512_MODEL"; do
  if [[ ! -e "$model" ]]; then
    echo "model not found: $model" >&2
    exit 2
  fi
done

extra_args=()
if [[ "$REUSE_CACHE" == "1" ]]; then
  extra_args+=(--reuse-cache)
fi

"$PYTHON_BIN" "$ROOT/src/analysis/adaptive_profile_policy.py" \
  --data "$DATA" \
  --profile "p640=$P640_MODEL:640:$P640_MS" \
  --profile "p576=$P576_MODEL:576:$P576_MS" \
  --profile "p512=$P512_MODEL:512:$P512_MS" \
  --limit "$LIMIT" \
  --conf "$CONF" \
  --iou "$IOU" \
  --device "$DEVICE" \
  --cache-json "results/json/adaptive_profile_cache_${TAG}.json" \
  --json "results/json/adaptive_profile_policy_${TAG}.json" \
  --csv "results/raw_csv/adaptive_profile_policy_${TAG}.csv" \
  --md "docs/report/adaptive_profile_policy_${TAG}.md" \
  "${extra_args[@]}"

echo "adaptive profile report: docs/report/adaptive_profile_policy_${TAG}.md"

