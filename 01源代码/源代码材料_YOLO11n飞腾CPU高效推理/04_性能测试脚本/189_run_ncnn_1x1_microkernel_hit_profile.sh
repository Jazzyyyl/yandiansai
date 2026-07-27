#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
PROFILED_NCNN_ROOT="${PROFILED_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_1x1_microkernel_profiled}"
PROFILED_NCNN_BUILD="${PROFILED_NCNN_BUILD:-$PROFILED_NCNN_ROOT/build-cpu}"
PROFILED_RUNNER_BUILD="${PROFILED_RUNNER_BUILD:-$ROOT/build/ncnn_runner_1x1_microkernel_profiled}"
PROFILED_RUNNER="${PROFILED_RUNNER:-$PROFILED_RUNNER_BUILD/ncnn_infer_bench}"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-0}"
RUNS="${RUNS:-20}"
BUILD="${BUILD:-1}"
INCLUDE_BELOW_GATE="${INCLUDE_BELOW_GATE:-1}"

RAW_PROFILE_JSON="${RAW_PROFILE_JSON:-results/json/ncnn_1x1_microkernel_hit_profile_raw.json}"
BENCH_JSON="${BENCH_JSON:-results/json/ncnn_1x1_microkernel_hit_profile_bench.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_1x1_microkernel_hit_profile.json}"
CSV="${CSV:-results/raw_csv/ncnn_1x1_microkernel_hit_profile.csv}"
MD="${MD:-docs/report/ncnn_1x1_microkernel_hit_profile.md}"

mkdir -p \
  "$(dirname "$RAW_PROFILE_JSON")" "$(dirname "$BENCH_JSON")" "$(dirname "$OUT_JSON")" \
  "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ ! -d "$PROFILED_NCNN_ROOT/src" ]]; then
  if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
    echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
    exit 2
  fi
  log_cmd "create isolated profiled 1x1 microkernel ncnn source"
  mkdir -p "$PROFILED_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$PROFILED_NCNN_ROOT"
    tar -xf -
  )
fi

if [[ "$BUILD" == "1" || ! -x "$PROFILED_RUNNER" ]]; then
  log_cmd "patch profiled 1x1 microkernel candidate"
  BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
  MICRO_NCNN_ROOT="$PROFILED_NCNN_ROOT" \
  INCLUDE_BELOW_GATE="$INCLUDE_BELOW_GATE" \
  bash "$ROOT/scripts/187_patch_ncnn_1x1_microkernel_candidate.sh"

  log_cmd "configure profiled microkernel candidate ncnn"
  cmake -S "$PROFILED_NCNN_ROOT" -B "$PROFILED_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build profiled microkernel candidate ncnn static library"
  cmake --build "$PROFILED_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build profiled microkernel candidate runner"
  NCNN_ROOT="$PROFILED_NCNN_ROOT" \
  NCNN_BUILD_DIR="$PROFILED_NCNN_BUILD" \
  BUILD_DIR="$PROFILED_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$PROFILED_RUNNER" ]]; then
  echo "missing profiled runner: $PROFILED_RUNNER" >&2
  exit 3
fi

rm -f "$RAW_PROFILE_JSON" "$BENCH_JSON"

log_cmd "run profiled 1x1 microkernel inference"
PHYT_1X1_MICROKERNEL_PROFILE_OUT="$RAW_PROFILE_JSON" \
PHYT_1X1_MICROKERNEL_PROFILE_LABEL="yolo11n_640_threads${THREADS}_runs${RUNS}" \
"$PROFILED_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BENCH_JSON"

if [[ ! -s "$RAW_PROFILE_JSON" ]]; then
  echo "microkernel profile was not written: $RAW_PROFILE_JSON" >&2
  exit 4
fi

log_cmd "summarize profiled 1x1 microkernel hits"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_1x1_microkernel_hit_profile_report.py" \
  --raw-json "$RAW_PROFILE_JSON" \
  --bench-json "$BENCH_JSON" \
  --runs "$RUNS" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD"

echo "1x1 microkernel hit profile md: $MD"

