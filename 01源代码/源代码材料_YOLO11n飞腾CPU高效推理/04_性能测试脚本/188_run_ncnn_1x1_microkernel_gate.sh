#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_RUNNER="${BASE_RUNNER:-$BASE_RUNNER_BUILD/ncnn_infer_bench}"
BASE_DUMP="${BASE_DUMP:-$BASE_RUNNER_BUILD/ncnn_dump_output}"

MICRO_NCNN_ROOT="${MICRO_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_1x1_microkernel_candidate}"
MICRO_NCNN_BUILD="${MICRO_NCNN_BUILD:-$MICRO_NCNN_ROOT/build-cpu}"
MICRO_RUNNER_BUILD="${MICRO_RUNNER_BUILD:-$ROOT/build/ncnn_runner_1x1_microkernel_candidate}"
MICRO_RUNNER="${MICRO_RUNNER:-$MICRO_RUNNER_BUILD/ncnn_infer_bench}"
MICRO_DUMP="${MICRO_DUMP:-$MICRO_RUNNER_BUILD/ncnn_dump_output}"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-10}"
BUILD="${BUILD:-1}"
INCLUDE_BELOW_GATE="${INCLUDE_BELOW_GATE:-0}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.02}"
GATE_MEAN_ABS="${GATE_MEAN_ABS:-0.001}"
GATE_MAX_ABS="${GATE_MAX_ABS:-0.05}"
GATE_COSINE="${GATE_COSINE:-0.99999}"

BASE_JSON="${BASE_JSON:-results/json/ncnn_1x1_microkernel_gate_baseline.json}"
MICRO_JSON="${MICRO_JSON:-results/json/ncnn_1x1_microkernel_gate_candidate.json}"
BASE_OUT_JSON="${BASE_OUT_JSON:-results/json/ncnn_1x1_microkernel_gate_baseline_output.json}"
MICRO_OUT_JSON="${MICRO_OUT_JSON:-results/json/ncnn_1x1_microkernel_gate_candidate_output.json}"
BASE_OUT_BIN="${BASE_OUT_BIN:-results/ablation/ncnn_1x1_microkernel_gate_baseline_out0.bin}"
MICRO_OUT_BIN="${MICRO_OUT_BIN:-results/ablation/ncnn_1x1_microkernel_gate_candidate_out0.bin}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_1x1_microkernel_gate.json}"
CSV="${CSV:-results/raw_csv/ncnn_1x1_microkernel_gate.csv}"
MD="${MD:-docs/report/ncnn_1x1_microkernel_gate.md}"

mkdir -p \
  "$(dirname "$BASE_JSON")" "$(dirname "$MICRO_JSON")" "$(dirname "$BASE_OUT_JSON")" \
  "$(dirname "$BASE_OUT_BIN")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$BASE_RUNNER" || ! -x "$BASE_DUMP" ]]; then
  log_cmd "build baseline ncnn runner"
  NCNN_ROOT="$BASE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
  BUILD_DIR="$BASE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$BUILD" == "1" || ! -x "$MICRO_RUNNER" || ! -x "$MICRO_DUMP" ]]; then
  log_cmd "patch and build 1x1 microkernel candidate runner"
  BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
  MICRO_NCNN_ROOT="$MICRO_NCNN_ROOT" \
  INCLUDE_BELOW_GATE="$INCLUDE_BELOW_GATE" \
  bash "$ROOT/scripts/187_patch_ncnn_1x1_microkernel_candidate.sh"

  log_cmd "configure microkernel candidate ncnn"
  cmake -S "$MICRO_NCNN_ROOT" -B "$MICRO_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build microkernel candidate ncnn static library"
  cmake --build "$MICRO_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build microkernel candidate runner"
  NCNN_ROOT="$MICRO_NCNN_ROOT" \
  NCNN_BUILD_DIR="$MICRO_NCNN_BUILD" \
  BUILD_DIR="$MICRO_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$BASE_RUNNER" || ! -x "$MICRO_RUNNER" || ! -x "$BASE_DUMP" || ! -x "$MICRO_DUMP" ]]; then
  echo "missing baseline or candidate runner" >&2
  exit 3
fi

log_cmd "dump baseline synthetic out0 for consistency"
"$BASE_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$BASE_OUT_BIN" --out-json "$BASE_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "dump microkernel synthetic out0 for consistency"
"$MICRO_DUMP" \
  --param "$PARAM" --bin "$BIN" --out-bin "$MICRO_OUT_BIN" --out-json "$MICRO_OUT_JSON" \
  --input-size "$IMGSZ" --threads "$THREADS" --packing "$PACKING" --fill 0.01

log_cmd "run baseline tensor E2E gate"
"$BASE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BASE_JSON"

log_cmd "run microkernel tensor E2E gate"
"$MICRO_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$MICRO_JSON"

log_cmd "summarize 1x1 microkernel candidate gate"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_1x1_microkernel_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$MICRO_JSON" \
  --baseline-bin "$BASE_OUT_BIN" \
  --candidate-bin "$MICRO_OUT_BIN" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-speedup "$GATE_SPEEDUP" \
  --gate-mean-abs "$GATE_MEAN_ABS" \
  --gate-max-abs "$GATE_MAX_ABS" \
  --gate-cosine "$GATE_COSINE"

echo "microkernel gate report: $MD"

