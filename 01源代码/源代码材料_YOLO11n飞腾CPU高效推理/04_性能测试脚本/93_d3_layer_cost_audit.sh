#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUN_PROFILES="${RUN_PROFILES:-0}"
RUN_BOTTLENECK="${RUN_BOTTLENECK:-1}"
RUN_SOURCE_TIMERS="${RUN_SOURCE_TIMERS:-0}"

PROFILE_640_JSON="${PROFILE_640_JSON:-results/json/ncnn_extract_profile_yolo11n_640.json}"
PROFILE_576_JSON="${PROFILE_576_JSON:-results/json/ncnn_extract_profile_yolo11n_576.json}"
SOURCE_640_JSON="${SOURCE_640_JSON:-results/json/ncnn_source_timers_yolo11n_640.json}"
SOURCE_576_JSON="${SOURCE_576_JSON:-results/json/ncnn_source_timers_yolo11n_576.json}"
BOTTLENECK_JSON="${BOTTLENECK_JSON:-results/json/bottleneck_map.json}"
BASELINE_JSON="${BASELINE_JSON:-results/json/d3_baseline_freeze.json}"
OUT_JSON="${OUT_JSON:-results/json/d3_layer_cost_audit.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/d3_layer_cost_audit_targets.csv}"
OUT_MD="${OUT_MD:-docs/report/d3_model_anatomy_cost_audit.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-profiles) RUN_PROFILES=1; shift ;;
    --run-source-timers) RUN_SOURCE_TIMERS=1; shift ;;
    --skip-bottleneck) RUN_BOTTLENECK=0; shift ;;
    --profile-640-json) PROFILE_640_JSON="$2"; shift 2 ;;
    --profile-576-json) PROFILE_576_JSON="$2"; shift 2 ;;
    --source-640-json) SOURCE_640_JSON="$2"; shift 2 ;;
    --source-576-json) SOURCE_576_JSON="$2"; shift 2 ;;
    --bottleneck-json) BOTTLENECK_JSON="$2"; shift 2 ;;
    --baseline-json) BASELINE_JSON="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --csv) OUT_CSV="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$RUN_BOTTLENECK" == "1" || ! -f "$BOTTLENECK_JSON" ]]; then
  log_cmd "generate static bottleneck map"
  OUT_JSON="$BOTTLENECK_JSON" bash "$ROOT/scripts/54_make_bottleneck_map.sh"
fi

if [[ "$RUN_PROFILES" == "1" || ! -f "$PROFILE_640_JSON" || ! -f "$PROFILE_576_JSON" ]]; then
  log_cmd "run NCNN extract profile for 640"
  PARAM="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" \
  BIN="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin" \
  IMGSZ=640 \
  TENSOR_BIN="results/ablation/ncnn_video_input_tensors.bin" \
  TENSOR_JSON="results/json/ncnn_video_input_tensors.json" \
  INPUT_LIMIT=1 RUNS=1 WARMUP=1 THREADS=8 PACKING=1 \
  OUT_JSON="$PROFILE_640_JSON" \
  OUT_CSV="results/raw_csv/ncnn_extract_profile_yolo11n_640.csv" \
  OUT_MD="docs/report/ncnn_extract_profile_yolo11n_640.md" \
  bash "$ROOT/scripts/71_profile_ncnn_layers_runtime.sh"

  if [[ -f "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param" ]]; then
    log_cmd "run NCNN extract profile for 576"
    PARAM="models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param" \
    BIN="models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin" \
    IMGSZ=576 \
    TENSOR_BIN="results/ablation/ncnn_video_input_tensors_img576.bin" \
    TENSOR_JSON="results/json/ncnn_video_input_tensors_img576.json" \
    INPUT_LIMIT=1 RUNS=1 WARMUP=1 THREADS=8 PACKING=1 \
    OUT_JSON="$PROFILE_576_JSON" \
    OUT_CSV="results/raw_csv/ncnn_extract_profile_yolo11n_576.csv" \
    OUT_MD="docs/report/ncnn_extract_profile_yolo11n_576.md" \
    STATIC_PROFILE="results/json/ncnn_param_profile_yolo11n_576.json" \
    bash "$ROOT/scripts/71_profile_ncnn_layers_runtime.sh"
  fi
fi

if [[ "$RUN_SOURCE_TIMERS" == "1" ]]; then
  log_cmd "run profiled NCNN source timers"
  bash "$ROOT/scripts/76_run_ncnn_source_timer_matrix.sh"
fi

log_cmd "write D3 layer-cost audit"
"$PYTHON_BIN" "$ROOT/src/analysis/d3_layer_cost_audit.py" \
  --extract-profile "p640:$PROFILE_640_JSON" \
  --extract-profile "p576:$PROFILE_576_JSON" \
  --source-timer "p640:$SOURCE_640_JSON" \
  --source-timer "p576:$SOURCE_576_JSON" \
  --bottleneck-json "$BOTTLENECK_JSON" \
  --baseline-json "$BASELINE_JSON" \
  --json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "D3 layer audit json: $OUT_JSON"
echo "D3 layer audit csv: $OUT_CSV"
echo "D3 layer audit md: $OUT_MD"

