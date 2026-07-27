#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_RUNNER="${BASE_RUNNER:-$BASE_RUNNER_BUILD/ncnn_infer_bench}"
BASE_DUMP="${BASE_DUMP:-$BASE_RUNNER_BUILD/ncnn_dump_output}"

WINO_NCNN_ROOT="${WINO_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_blocked_candidate}"
WINO_NCNN_BUILD="${WINO_NCNN_BUILD:-$WINO_NCNN_ROOT/build-cpu}"
WINO_RUNNER_BUILD="${WINO_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_blocked_candidate}"
WINO_RUNNER="${WINO_RUNNER:-$WINO_RUNNER_BUILD/ncnn_infer_bench}"
WINO_DUMP="${WINO_DUMP:-$WINO_RUNNER_BUILD/ncnn_dump_output}"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-10}"
BUILD="${BUILD:-1}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.02}"
GATE_MEAN_ABS="${GATE_MEAN_ABS:-0.001}"
GATE_MAX_ABS="${GATE_MAX_ABS:-0.05}"
GATE_COSINE="${GATE_COSINE:-0.99999}"

BASE_JSON="${BASE_JSON:-results/json/ncnn_winograd_blocked_gate_baseline.json}"
WINO_JSON="${WINO_JSON:-results/json/ncnn_winograd_blocked_gate_candidate.json}"
BASE_OUT_JSON="${BASE_OUT_JSON:-results/json/ncnn_winograd_blocked_gate_baseline_output.json}"
WINO_OUT_JSON="${WINO_OUT_JSON:-results/json/ncnn_winograd_blocked_gate_candidate_output.json}"
BASE_OUT_BIN="${BASE_OUT_BIN:-results/ablation/ncnn_winograd_blocked_gate_baseline_out0.bin}"
WINO_OUT_BIN="${WINO_OUT_BIN:-results/ablation/ncnn_winograd_blocked_gate_candidate_out0.bin}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_winograd_blocked_gate.json}"
CSV="${CSV:-results/raw_csv/ncnn_winograd_blocked_gate.csv}"
MD="${MD:-docs/report/ncnn_winograd_blocked_gate.md}"

mkdir -p \
  "$(dirname "$BASE_JSON")" "$(dirname "$WINO_JSON")" "$(dirname "$BASE_OUT_JSON")" \
  "$(dirname "$BASE_OUT_BIN")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$BASE_RUNNER" || ! -x "$BASE_DUMP" ]]; then
  log_cmd "build baseline ncnn runner"
  NCNN_ROOT="$BASE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
  BUILD_DIR="$BASE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$BUILD" == "1" || ! -x "$WINO_RUNNER" || ! -x "$WINO_DUMP" ]]; then
  log_cmd "patch and build winograd blocked candidate runner"
  BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
  WINO_NCNN_ROOT="$WINO_NCNN_ROOT" \
  bash "$ROOT/scripts/192_patch_ncnn_winograd_blocked_candidate.sh"

  log_cmd "configure winograd blocked candidate ncnn"
  cmake -S "$WINO_NCNN_ROOT" -B "$WINO_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build winograd blocked candidate ncnn static library"
  cmake --build "$WINO_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build winograd blocked candidate runner"
  NCNN_ROOT="$WINO_NCNN_ROOT" \
  NCNN_BUILD_DIR="$WINO_NCNN_BUILD" \
  BUILD_DIR="$WINO_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$BASE_RUNNER" || ! -x "$WINO_RUNNER" || ! -x "$BASE_DUMP" || ! -x "$WINO_DUMP" ]]; then
  echo "missing baseline or candidate runner" >&2
  exit 3
fi

log_cmd "dump baseline synthetic out0 for consistency"
"$BASE_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$BASE_OUT_BIN" --out-json "$BASE_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "dump winograd blocked synthetic out0 for consistency"
"$WINO_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$WINO_OUT_BIN" --out-json "$WINO_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "run baseline tensor E2E gate"
"$BASE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BASE_JSON"

log_cmd "run winograd blocked tensor E2E gate"
"$WINO_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$WINO_JSON"

log_cmd "summarize winograd blocked candidate gate"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_winograd_blocked_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$WINO_JSON" \
  --baseline-bin "$BASE_OUT_BIN" \
  --candidate-bin "$WINO_OUT_BIN" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-speedup "$GATE_SPEEDUP" \
  --gate-mean-abs "$GATE_MEAN_ABS" \
  --gate-max-abs "$GATE_MAX_ABS" \
  --gate-cosine "$GATE_COSINE"

echo "winograd blocked gate report: $MD"

