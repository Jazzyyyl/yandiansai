#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

NCNN_ROOT="${NCNN_ROOT:-/home/thtf/opt/ncnn_20240410}"
MATRIX_ROOT="${MATRIX_ROOT:-build/ncnn_build_matrix}"
COMPILERS="${COMPILERS:-gcc}"
FAST_MATH_LIST="${FAST_MATH_LIST:-0,1}"
LTO_LIST="${LTO_LIST:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"
OUT_CSV="${OUT_CSV:-results/raw_csv/ncnn_phytium_build_matrix.csv}"
OUT_MD="${OUT_MD:-docs/report/ncnn_phytium_build_matrix.md}"

mkdir -p "$(dirname "$OUT_CSV")" "$(dirname "$OUT_MD")" "$MATRIX_ROOT"
echo "compiler,fast_math,lto,build_dir,status,runner_path,log_path" > "$OUT_CSV"

{
  echo "# NCNN Phytium Build Matrix"
  echo
  echo "Updated: $(date '+%F %T')"
  echo
  echo "| Compiler | Fast math | LTO | Status | Build dir | Log |"
  echo "|---|---:|---:|---|---|---|"
} > "$OUT_MD"

IFS=',' read -r -a compiler_arr <<< "$COMPILERS"
IFS=',' read -r -a fast_arr <<< "$FAST_MATH_LIST"
IFS=',' read -r -a lto_arr <<< "$LTO_LIST"

for compiler in "${compiler_arr[@]}"; do
  compiler="$(echo "$compiler" | xargs)"
  case "$compiler" in
    gcc)
      export CC="${CC_GCC:-gcc}"
      export CXX="${CXX_GCC:-g++}"
      ;;
    clang)
      export CC="${CC_CLANG:-clang}"
      export CXX="${CXX_CLANG:-clang++}"
      ;;
    *)
      echo "unknown compiler: $compiler" >&2
      exit 2
      ;;
  esac
  for fast in "${fast_arr[@]}"; do
    fast="$(echo "$fast" | xargs)"
    for lto in "${lto_arr[@]}"; do
      lto="$(echo "$lto" | xargs)"
      build_dir="$MATRIX_ROOT/${compiler}_fast${fast}_lto${lto}"
      log_path="results/logs/ncnn_build_${compiler}_fast${fast}_lto${lto}.log"
      cxx_flags="-O3 -Wall -Wextra"
      if [[ "$fast" == "1" ]]; then
        cxx_flags="$cxx_flags -ffast-math"
      fi
      if [[ "$lto" == "1" ]]; then
        cxx_flags="$cxx_flags -flto"
      fi
      fast_opt="OFF"
      if [[ "$fast" == "1" ]]; then
        fast_opt="ON"
      fi
      status="pass"
      runner="$build_dir/ncnn_extract_profile"
      log_cmd "build $compiler fast_math=$fast lto=$lto"
      if ! cmake -S "$ROOT/src/ncnn" -B "$build_dir" \
          -DCMAKE_BUILD_TYPE=Release \
          -DNCNN_ROOT="$NCNN_ROOT" \
          -DNCNN_BUILD_DIR="${NCNN_BUILD_DIR:-$NCNN_ROOT/build-cpu}" \
          -DPHYT_FAST_MATH="$fast_opt" \
          -DCMAKE_CXX_FLAGS_RELEASE="$cxx_flags" > "$log_path" 2>&1; then
        status="configure_failed"
      elif ! cmake --build "$build_dir" --config Release --parallel "$JOBS" >> "$log_path" 2>&1; then
        status="build_failed"
      fi
      echo "$compiler,$fast,$lto,$build_dir,$status,$runner,$log_path" >> "$OUT_CSV"
      echo "| $compiler | $fast | $lto | $status | \`$build_dir\` | \`$log_path\` |" >> "$OUT_MD"
    done
  done
done

echo "build matrix csv: $OUT_CSV"
echo "build matrix md: $OUT_MD"

