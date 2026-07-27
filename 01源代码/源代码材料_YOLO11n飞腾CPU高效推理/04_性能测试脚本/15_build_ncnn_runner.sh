#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
NCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"

if [[ -f "$ROOT/env/aor_math.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/env/aor_math.env"
fi

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DNCNN_ROOT="$NCNN_ROOT"
  -DNCNN_BUILD_DIR="$NCNN_BUILD_DIR"
)
if [[ -n "${AOR_MATH_ROOT:-}" ]]; then
  CMAKE_ARGS+=(-DAOR_MATH_ROOT="$AOR_MATH_ROOT")
fi
if [[ -n "${AOR_MATH_LIB:-}" ]]; then
  CMAKE_ARGS+=(-DAOR_MATH_LIB="$AOR_MATH_LIB")
fi

cmake -S "$ROOT/src/ncnn" -B "$BUILD_DIR" \
  "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" --config Release --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"
echo "built: $BUILD_DIR/ncnn_infer_bench"
echo "built: $BUILD_DIR/ncnn_tensor_e2e"
echo "built: $BUILD_DIR/ncnn_video_e2e"
echo "built: $BUILD_DIR/ncnn_tail_decode_fast"
echo "built: $BUILD_DIR/ncnn_tail_decode_predict"
echo "built: $BUILD_DIR/ncnn_compare_input_pair"
echo "built: $BUILD_DIR/ncnn_preprocess_bench"
echo "built: $BUILD_DIR/phytium_mathlib_microbench"
echo "built: $BUILD_DIR/aor_ncnn_mathbench"
echo "built: $BUILD_DIR/phytium_preprocess_adapter_bench"
echo "built: $BUILD_DIR/ncnn_1x1_bypass_microbench"
echo "built: $BUILD_DIR/ncnn_winograd_input_fusion_microbench"
echo "built: $BUILD_DIR/ncnn_direct3x3s2_microbench"
echo "built: $BUILD_DIR/ncnn_intermediate_replay"
echo "built: $BUILD_DIR/first_layer_blob2_fusion_probe"
if [[ -x "$BUILD_DIR/ffmpeg_video_io_bench" ]]; then
  echo "built: $BUILD_DIR/ffmpeg_video_io_bench"
fi
if [[ -x "$BUILD_DIR/ffmpeg_preprocess_fusion_bench" ]]; then
  echo "built: $BUILD_DIR/ffmpeg_preprocess_fusion_bench"
fi

