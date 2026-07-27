#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

# Reproducible build entry for the current Direction-1 Winograd source-level
# candidate: blocked input-pack + pack8 output fast path + TILE_N=88.

VARIANT="${VARIANT:-gemm_n88_top1_output}"
PRESET="${PRESET:-n88_top1}"

BASE_NCNN_ROOT="${BASE_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
CAND_NCNN_ROOT="${CAND_NCNN_ROOT:-/home/thtf/opt/ncnn_20240410_winograd_${VARIANT}}"
CAND_NCNN_BUILD="${CAND_NCNN_BUILD:-$CAND_NCNN_ROOT/build-cpu}"
CAND_RUNNER_BUILD="${CAND_RUNNER_BUILD:-$ROOT/build/ncnn_runner_winograd_${VARIANT}}"

BUILD_RUNNER="${BUILD_RUNNER:-1}"

if [[ ! -d "$BASE_NCNN_ROOT/src" ]]; then
  echo "missing base ncnn source: $BASE_NCNN_ROOT" >&2
  exit 2
fi

if [[ ! -d "$CAND_NCNN_ROOT/src" ]]; then
  log_cmd "create isolated ncnn source: $CAND_NCNN_ROOT"
  mkdir -p "$CAND_NCNN_ROOT"
  (
    cd "$BASE_NCNN_ROOT"
    tar --exclude='./build-cpu' --exclude='./build-cpu-profiled' --exclude='./build' -cf - .
  ) | (
    cd "$CAND_NCNN_ROOT"
    tar -xf -
  )
fi

log_cmd "apply Winograd blocked input-pack"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_blocked_input_pack.py" \
  --ncnn-root "$CAND_NCNN_ROOT" \
  --project-root "$ROOT"

log_cmd "apply Winograd pack8 output fast path"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_output_fastpath.py" \
  --ncnn-root "$CAND_NCNN_ROOT"

log_cmd "apply Winograd tile override preset=$PRESET"
"$PYTHON_BIN" "$ROOT/src/analysis/patch_ncnn_winograd_tile_override.py" \
  --ncnn-root "$CAND_NCNN_ROOT" \
  --preset "$PRESET"

log_cmd "configure candidate ncnn"
cmake -S "$CAND_NCNN_ROOT" -B "$CAND_NCNN_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF \
  -DNCNN_BUILD_TOOLS=OFF \
  -DNCNN_BUILD_EXAMPLES=OFF \
  -DNCNN_BUILD_TESTS=OFF \
  -DNCNN_BUILD_BENCHMARK=OFF

log_cmd "build candidate ncnn static library"
cmake --build "$CAND_NCNN_BUILD" --target ncnn --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"

if [[ "$BUILD_RUNNER" == "1" ]]; then
  log_cmd "build candidate runner"
  NCNN_ROOT="$CAND_NCNN_ROOT" \
  NCNN_BUILD_DIR="$CAND_NCNN_BUILD" \
  BUILD_DIR="$CAND_RUNNER_BUILD" \
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

cat <<EOF
WINOGRAD_N88_CANDIDATE_READY
variant=$VARIANT
preset=$PRESET
ncnn_root=$CAND_NCNN_ROOT
ncnn_build=$CAND_NCNN_BUILD
runner_build=$CAND_RUNNER_BUILD
runner=$CAND_RUNNER_BUILD/ncnn_infer_bench
video_runner=$CAND_RUNNER_BUILD/ncnn_video_e2e

Formal tensor gate:
  VARIANT=$VARIANT APPLY_BLOCKED=1 APPLY_TILE=1 PRESET=$PRESET WARMUP=3 RUNS=10 GATE_SPEEDUP=1.015 bash scripts/206_run_ncnn_winograd_output_fastpath_gate.sh

Native video transfer gate:
  MAX_FRAMES=100 THREADS=8 PACKING=1 WARMUP=2 DRAW=1 bash scripts/208_run_ncnn_winograd_n88_video_gate.sh
EOF

