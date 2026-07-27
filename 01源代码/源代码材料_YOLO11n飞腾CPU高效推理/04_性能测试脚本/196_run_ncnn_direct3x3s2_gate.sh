#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_RUNNER="${BASE_RUNNER:-$BASE_RUNNER_BUILD/ncnn_infer_bench}"
BASE_DUMP="${BASE_DUMP:-$BASE_RUNNER_BUILD/ncnn_dump_output}"

DIRECT_NCNN_ROOT="${DIRECT_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_direct3x3s2_candidate}"
DIRECT_NCNN_BUILD="${DIRECT_NCNN_BUILD:-$DIRECT_NCNN_ROOT/build-cpu}"
DIRECT_RUNNER_BUILD="${DIRECT_RUNNER_BUILD:-$ROOT/build/ncnn_runner_direct3x3s2_candidate}"
DIRECT_RUNNER="${DIRECT_RUNNER:-$DIRECT_RUNNER_BUILD/ncnn_infer_bench}"
DIRECT_DUMP="${DIRECT_DUMP:-$DIRECT_RUNNER_BUILD/ncnn_dump_output}"
PATCH_MODE="${PATCH_MODE:-both}"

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
GATE_MEAN_ABS="${GATE_MEAN_ABS:-0.01}"
GATE_MAX_ABS="${GATE_MAX_ABS:-0.25}"
GATE_COSINE="${GATE_COSINE:-0.999}"

BASE_JSON="${BASE_JSON:-results/json/ncnn_direct3x3s2_gate_baseline.json}"
DIRECT_JSON="${DIRECT_JSON:-results/json/ncnn_direct3x3s2_gate_candidate.json}"
BASE_OUT_JSON="${BASE_OUT_JSON:-results/json/ncnn_direct3x3s2_gate_baseline_output.json}"
DIRECT_OUT_JSON="${DIRECT_OUT_JSON:-results/json/ncnn_direct3x3s2_gate_candidate_output.json}"
BASE_OUT_BIN="${BASE_OUT_BIN:-results/ablation/ncnn_direct3x3s2_gate_baseline_out0.bin}"
DIRECT_OUT_BIN="${DIRECT_OUT_BIN:-results/ablation/ncnn_direct3x3s2_gate_candidate_out0.bin}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_direct3x3s2_gate.json}"
CSV="${CSV:-results/raw_csv/ncnn_direct3x3s2_gate.csv}"
MD="${MD:-docs/report/ncnn_direct3x3s2_gate.md}"

mkdir -p \
  "$(dirname "$BASE_JSON")" "$(dirname "$DIRECT_JSON")" "$(dirname "$BASE_OUT_JSON")" \
  "$(dirname "$BASE_OUT_BIN")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$BASE_RUNNER" || ! -x "$BASE_DUMP" ]]; then
  log_cmd "build baseline ncnn runner"
  NCNN_ROOT="$BASE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
  BUILD_DIR="$BASE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$BUILD" == "1" || ! -x "$DIRECT_RUNNER" || ! -x "$DIRECT_DUMP" ]]; then
  log_cmd "patch and build direct3x3s2 candidate runner"
  BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
  DIRECT_NCNN_ROOT="$DIRECT_NCNN_ROOT" \
  PATCH_MODE="$PATCH_MODE" \
  bash "$ROOT/scripts/195_patch_ncnn_direct3x3s2_candidate.sh"

  log_cmd "configure direct3x3s2 candidate ncnn"
  cmake -S "$DIRECT_NCNN_ROOT" -B "$DIRECT_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build direct3x3s2 candidate ncnn static library"
  cmake --build "$DIRECT_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build direct3x3s2 candidate runner"
  NCNN_ROOT="$DIRECT_NCNN_ROOT" \
  NCNN_BUILD_DIR="$DIRECT_NCNN_BUILD" \
  BUILD_DIR="$DIRECT_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$BASE_RUNNER" || ! -x "$DIRECT_RUNNER" || ! -x "$BASE_DUMP" || ! -x "$DIRECT_DUMP" ]]; then
  echo "missing baseline or candidate runner" >&2
  exit 3
fi

log_cmd "dump baseline synthetic out0 for consistency"
"$BASE_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$BASE_OUT_BIN" --out-json "$BASE_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "dump direct3x3s2 synthetic out0 for consistency"
"$DIRECT_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$DIRECT_OUT_BIN" --out-json "$DIRECT_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "run baseline tensor E2E gate"
"$BASE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BASE_JSON"

log_cmd "run direct3x3s2 tensor E2E gate"
"$DIRECT_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$DIRECT_JSON"

log_cmd "summarize direct3x3s2 candidate gate"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_direct3x3s2_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$DIRECT_JSON" \
  --baseline-bin "$BASE_OUT_BIN" \
  --candidate-bin "$DIRECT_OUT_BIN" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-speedup "$GATE_SPEEDUP" \
  --gate-mean-abs "$GATE_MEAN_ABS" \
  --gate-max-abs "$GATE_MAX_ABS" \
  --gate-cosine "$GATE_COSINE"

echo "direct3x3s2 gate report: $MD"

