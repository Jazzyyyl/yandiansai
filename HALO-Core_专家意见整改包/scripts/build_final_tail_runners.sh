#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
output_dir="$experiment/build_final_tail"
source="$project/deploy/phytium/halo_tail_benchmark.cpp"
compiler=/usr/bin/c++
mkdir -p "$output_dir"

build_one() {
  local name=$1 root=$2 build=$3
  local output="$output_dir/halo_tail_benchmark_$name"
  "$compiler" -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
    -I"$root/src" -I"$build/src" "$source" -o "$output" \
    "$build/src/libncnn.a" -lpthread \
    /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so \
    /usr/lib/aarch64-linux-gnu/libpthread.so
}

build_one stock /home/thtf/opt/ncnn_20240410_stock_review /home/thtf/opt/ncnn_20240410_stock_review/build-cpu
build_one hc44 /home/thtf/opt/ncnn_20240410_hc44_review /home/thtf/opt/ncnn_20240410_hc44_review/build-cpu

{
  "$compiler" --version | head -1
  sha256sum "$source" \
    /home/thtf/opt/ncnn_20240410_stock_review/build-cpu/src/libncnn.a \
    /home/thtf/opt/ncnn_20240410_hc44_review/build-cpu/src/libncnn.a \
    "$output_dir/halo_tail_benchmark_stock" "$output_dir/halo_tail_benchmark_hc44"
} > "$output_dir/build_manifest.txt"
