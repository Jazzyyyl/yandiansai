#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
BASE_NCNN_BUILD="${BASE_NCNN_BUILD:-$BASE_NCNN_ROOT/build-cpu}"
BASE_RUNNER_BUILD="${BASE_RUNNER_BUILD:-$ROOT/build/ncnn_runner}"
BASE_RUNNER="${BASE_RUNNER:-$BASE_RUNNER_BUILD/ncnn_infer_bench}"

CANDIDATE_NCNN_ROOT="${CANDIDATE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_1x1_direct_candidate}"
CANDIDATE_NCNN_BUILD="${CANDIDATE_NCNN_BUILD:-$CANDIDATE_NCNN_ROOT/build-cpu}"
CANDIDATE_RUNNER_BUILD="${CANDIDATE_RUNNER_BUILD:-$ROOT/build/ncnn_runner_1x1_direct_candidate}"
CANDIDATE_RUNNER="${CANDIDATE_RUNNER:-$CANDIDATE_RUNNER_BUILD/ncnn_infer_bench}"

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

BASE_JSON="${BASE_JSON:-results/json/ncnn_1x1_direct_gate_baseline.json}"
CANDIDATE_JSON="${CANDIDATE_JSON:-results/json/ncnn_1x1_direct_gate_candidate.json}"
OUT_JSON="${OUT_JSON:-results/json/ncnn_1x1_direct_gate.json}"
CSV="${CSV:-results/raw_csv/ncnn_1x1_direct_gate.csv}"
MD="${MD:-docs/report/ncnn_1x1_direct_gate.md}"

mkdir -p "$(dirname "$BASE_JSON")" "$(dirname "$CANDIDATE_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")"

if [[ "$BUILD" == "1" || ! -x "$BASE_RUNNER" ]]; then
  log_cmd "build baseline ncnn runner"
  NCNN_ROOT="$BASE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$BASE_NCNN_BUILD" \
  BUILD_DIR="$BASE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$BUILD" == "1" || ! -x "$CANDIDATE_RUNNER" ]]; then
  log_cmd "patch and build 1x1 direct candidate runner"
  BASE_NCNN_ROOT="$BASE_NCNN_ROOT" \
  CANDIDATE_NCNN_ROOT="$CANDIDATE_NCNN_ROOT" \
  bash "$ROOT/scripts/185_patch_ncnn_1x1_direct_candidate.sh"

  log_cmd "configure candidate ncnn"
  cmake -S "$CANDIDATE_NCNN_ROOT" -B "$CANDIDATE_NCNN_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF

  log_cmd "build candidate ncnn static library"
  cmake --build "$CANDIDATE_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

  log_cmd "build candidate runner"
  NCNN_ROOT="$CANDIDATE_NCNN_ROOT" \
  NCNN_BUILD_DIR="$CANDIDATE_NCNN_BUILD" \
  BUILD_DIR="$CANDIDATE_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ ! -x "$BASE_RUNNER" ]]; then
  echo "missing baseline runner: $BASE_RUNNER" >&2
  exit 3
fi
if [[ ! -x "$CANDIDATE_RUNNER" ]]; then
  echo "missing candidate runner: $CANDIDATE_RUNNER" >&2
  exit 4
fi

log_cmd "run baseline tensor E2E gate"
"$BASE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$BASE_JSON"

log_cmd "run candidate tensor E2E gate"
"$CANDIDATE_RUNNER" \
  --param "$PARAM" --bin "$BIN" --input-bin "$INPUT_BIN" --input-size "$IMGSZ" \
  --threads "$THREADS" --packing "$PACKING" --warmup "$WARMUP" --runs "$RUNS" \
  > "$CANDIDATE_JSON"

log_cmd "summarize 1x1 direct candidate gate"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_1x1_direct_gate_report.py" \
  --baseline-json "$BASE_JSON" \
  --candidate-json "$CANDIDATE_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-speedup "$GATE_SPEEDUP"

echo "baseline json: $BASE_JSON"
echo "candidate json: $CANDIDATE_JSON"
echo "1x1 direct gate report: $MD"

