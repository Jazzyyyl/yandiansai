#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_exact_profiled}"
PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_phase_profiled}"
PROFILED_NCNN_BUILD="${PROFILED_NCNN_BUILD:-$PROFILED_NCNN_ROOT/build-cpu-profiled}"
PROFILED_RUNNER_BUILD="${PROFILED_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_phase}"
RUNNER="${RUNNER:-$PROFILED_RUNNER_BUILD/ncnn_infer_bench}"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-0}"
RUNS="${RUNS:-2}"
BUILD="${BUILD:-1}"

RAW_JSON="${RAW_JSON:-results/json/ncnn_winograd_phase_profile_raw.json}"
SUMMARY_JSON="${SUMMARY_JSON:-results/json/ncnn_winograd_phase_source_summary.json}"
SOURCE_CSV="${SOURCE_CSV:-results/raw_csv/ncnn_winograd_phase_source_rows.csv}"
SOURCE_MD="${SOURCE_MD:-docs/report/ncnn_winograd_phase_source_timer.md}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_phase_profile.json}"
CSV="${CSV:-results/raw_csv/ncnn_winograd_phase_profile.csv}"
MD="${MD:-docs/report/ncnn_winograd_phase_profile.md}"

mkdir -p \
  "$(dirname "$RAW_JSON")" "$(dirname "$SUMMARY_JSON")" "$(dirname "$SOURCE_CSV")" \
  "$(dirname "$SOURCE_MD")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$RUNNER" ]]; then
  if [[ ! -d "$PROFILED_NCNN_ROOT/src" ]]; then
    if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
      echo "missing base profiled ncnn source: $BASE_NCNN_ROOT" >&2
      exit 2
    fi
    log_cmd "create isolated winograd phase profiled ncnn source"
    mkdir -p "$PROFILED_NCNN_ROOT"
    (
      cd "$BASE_NCNN_ROOT"
      tar --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
    ) | (
      cd "$PROFILED_NCNN_ROOT"
      tar -xf -
    )
  fi

  if [[ ! -f "$PROFILED_NCNN_ROOT/src/phyt_profile.cpp" ]]; then
    log_cmd "apply exact source timers to winograd phase tree"
    PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" bash "$ROOT/scripts/179_patch_ncnn_conv_exact_timers.sh"
  fi

  log_cmd "patch fp16sa winograd63 phase timers"
  "$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_phase_timers.py" \
    --ncnn-root "$PROFILED_NCNN_ROOT"

  log_cmd "build winograd phase profiled ncnn and runners"
  PROFILED_NCNN_ROOT="$PROFILED_NCNN_ROOT" \
  PROFILED_NCNN_BUILD="$PROFILED_NCNN_BUILD" \
  PROFILED_RUNNER_BUILD="$PROFILED_RUNNER_BUILD" \
  bash "$ROOT/scripts/75_build_ncnn_profiled.sh"
fi

if [[ ! -x "$RUNNER" ]]; then
  echo "missing winograd phase runner: $RUNNER" >&2
  exit 3
fi

log_cmd "run source timer profile with winograd phases"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_source_timer_report.py" \
  --bench "$RUNNER" \
  --param "$PARAM" \
  --bin "$BIN" \
  --input-bin "$INPUT_BIN" \
  --input-size "$IMGSZ" \
  --label "yolo11n_${IMGSZ}_winograd_phase" \
  --threads "$THREADS" \
  --packing "$PACKING" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --raw-json "$RAW_JSON" \
  --summary-json "$SUMMARY_JSON" \
  --csv "$SOURCE_CSV" \
  --md "$SOURCE_MD"

log_cmd "summarize winograd phase profile"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_winograd_phase_report.py" \
  --summary-json "$SUMMARY_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "winograd phase source summary: $SUMMARY_JSON"
echo "winograd phase report: $MD"

