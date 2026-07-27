#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SRC_PARAM="${SRC_PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
SRC_BIN="${SRC_BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
GRAPH_JSON="${GRAPH_JSON:-results/json/graph_innovation_yolo11n.json}"
TOPK_LIST="${TOPK_LIST:-4,12,all}"
OUT_ROOT="${OUT_ROOT:-models/ncnn/fused_silu}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-param) SRC_PARAM="$2"; shift 2 ;;
    --src-bin) SRC_BIN="$2"; shift 2 ;;
    --graph-json) GRAPH_JSON="$2"; shift 2 ;;
    --topk-list) TOPK_LIST="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

IFS=',' read -r -a topks <<< "$TOPK_LIST"
for topk in "${topks[@]}"; do
  topk="$(echo "$topk" | xargs)"
  [[ -z "$topk" ]] && continue
  name="top${topk}"
  if [[ "$topk" == "all" ]]; then
    name="all"
  fi
  out_dir="$OUT_ROOT/yolo11n_silu_fused_${name}"
  "$PYTHON_BIN" "$ROOT/src/analysis/rewrite_ncnn_conv_silu.py" \
    --src-param "$SRC_PARAM" \
    --src-bin "$SRC_BIN" \
    --graph-json "$GRAPH_JSON" \
    --topk "$topk" \
    --out-dir "$out_dir" \
    --json "results/json/rewrite_ncnn_conv_silu_${name}.json"
done

echo "fused SiLU model root: $OUT_ROOT"

