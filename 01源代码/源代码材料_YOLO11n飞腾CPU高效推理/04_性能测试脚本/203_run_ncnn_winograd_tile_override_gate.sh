#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PRESET="${PRESET:-m16_top2}"
CUSTOM_OVERRIDE="${CUSTOM_OVERRIDE:-}"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_RUNNER="${BASE_RUNNER:-$BASE_RUNNER_BUILD/ncnn_infer_bench}"
BASE_DUMP="${BASE_DUMP:-$BASE_RUNNER_BUILD/ncnn_dump_output}"

TILE_NCNN_ROOT="${TILE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_tile_${PRESET}}"
TILE_NCNN_BUILD="${TILE_NCNN_BUILD:-$TILE_NCNN_ROOT/build-cpu}"
TILE_RUNNER_BUILD="${TILE_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_tile_${PRESET}}"
TILE_RUNNER="${TILE_RUNNER:-$TILE_RUNNER_BUILD/ncnn_infer_bench}"
TILE_DUMP="${TILE_DUMP:-$TILE_RUNNER_BUILD/ncnn_dump_output}"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-8}"
BUILD="${BUILD:-1}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.02}"
GATE_MEAN_ABS="${GATE_MEAN_ABS:-0.001}"
GATE_MAX_ABS="${GATE_MAX_ABS:-0.05}"
GATE_COSINE="${GATE_COSINE:-0.99999}"

BASE_JSON="${BASE_JSON:-results/json/ncnn_winograd_tile_${PRESET}_baseline.json}"
TILE_JSON="${TILE_JSON:-results/json/ncnn_winograd_tile_${PRESET}_candidate.json}"
BASE_OUT_JSON="${BASE_OUT_JSON:-results/json/ncnn_winograd_tile_${PRESET}_baseline_output.json}"
TILE_OUT_JSON="${TILE_OUT_JSON:-results/json/ncnn_winograd_tile_${PRESET}_candidate_output.json}"
BASE_OUT_BIN="${BASE_OUT_BIN:-results/ablation/ncnn_winograd_tile_${PRESET}_baseline_out0.bin}"
TILE_OUT_BIN="${TILE_OUT_BIN:-results/ablation/ncnn_winograd_tile_${PRESET}_candidate_out0.bin}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_tile_${PRESET}_gate.json}"
CSV="${CSV:-results/raw_csv/ncnn_winograd_tile_${PRESET}_gate.csv}"
MD="${MD:-docs/report/ncnn_winograd_tile_${PRESET}_gate.md}"

mkdir -p \
  "$(dirname "$BASE_JSON")" "$(dirname "$TILE_JSON")" "$(dirname "$BASE_OUT_JSON")" \
  "$(dirname "$BASE_OUT_BIN")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$BASE_RUNNER" || ! -x "$BASE_DUMP" ]]; then
  log_cmd "build baseline ncnn runner"
  NCNN_ROOT="$BASE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
  BUILD_DIR="$BASE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$BUILD" == "1" || ! -x "$TILE_RUNNER" || ! -x "$TILE_DUMP" ]]; then
  if [[ ! -d "$TILE_NCNN_ROOT/src" ]]; then
    if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
      echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
      exit 2
    fi
    log_cmd "create isolated winograd tile override ncnn source"
    mkdir -p "$TILE_NCNN_ROOT"
    (
      cd "$BASE_NCNN_ROOT"
      tar --exclude='./build-cpu' --exclude='./build' -cf - .
    ) | (
      cd "$TILE_NCNN_ROOT"
      tar -xf -
    )
  fi

  log_cmd "patch Winograd tile override preset=$PRESET"
  if [[ -n "$CUSTOM_OVERRIDE" ]]; then
    "$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_tile_override.py" \
      --ncnn-root "$TILE_NCNN_ROOT" --preset "$PRESET" --override "$CUSTOM_OVERRIDE"
  else
    "$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_tile_override.py" \
      --ncnn-root "$TILE_NCNN_ROOT" --preset "$PRESET"
  fi

  log_cmd "configure winograd tile override ncnn"
  cmake -S "$TILE_NCNN_ROOT" -B "$TILE_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build winograd tile override ncnn static library"
  cmake --build "$TILE_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build winograd tile override runner"
  NCNN_ROOT="$TILE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$TILE_NCNN_BUILD" \
  BUILD_DIR="$TILE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$BASE_RUNNER" || ! -x "$TILE_RUNNER" || ! -x "$BASE_DUMP" || ! -x "$TILE_DUMP" ]]; then
  echo "missing baseline or tile override runner" >&2
  exit 3
fi

log_cmd "dump baseline synthetic out0 for consistency"
"$BASE_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$BASE_OUT_BIN" --out-json "$BASE_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "dump winograd tile override synthetic out0 for consistency"
"$TILE_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$TILE_OUT_BIN" --out-json "$TILE_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "run baseline tensor E2E gate"
"$BASE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BASE_JSON"

log_cmd "run winograd tile override tensor E2E gate"
"$TILE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$TILE_JSON"

log_cmd "summarize winograd tile override gate"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_winograd_blocked_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$TILE_JSON" \
  --baseline-bin "$BASE_OUT_BIN" \
  --candidate-bin "$TILE_OUT_BIN" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-speedup "$GATE_SPEEDUP" \
  --gate-mean-abs "$GATE_MEAN_ABS" \
  --gate-max-abs "$GATE_MAX_ABS" \
  --gate-cosine "$GATE_COSINE"

echo "winograd tile override gate report: $MD"

