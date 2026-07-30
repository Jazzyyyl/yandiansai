#!/usr/bin/env bash
set -euo pipefail

if [[ ${EUID:-$(id -u)} -ne 0 ]]; then
  echo "collect_final_model_perf.sh must run as root because perf_event_paranoid=3" >&2
  exit 2
fi

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
output_dir="$experiment/platform_final_model"
perf_bin="$experiment/platform/perf_user/usr/lib/linux-tools-5.4.18-110/perf"
input_bin="$project/results/ablation/ncnn_video_input_tensors.bin"
param="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param"
model="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin"
stock_runner="$project/build/expert_review_ncnn_stock/ncnn_infer_bench"
halo_runner="$project/build/expert_review_ncnn_hc44/ncnn_infer_bench"
events=cycles,instructions,cache-references,cache-misses,context-switches,cpu-migrations,page-faults

test ! -e "$output_dir/PERF_COMPLETE"
mkdir -p "$output_dir"
common=(--param "$param" --bin "$model" --input-size 640 --threads 8 --warmup 10 --runs 1 \
  --input-bin "$input_bin" --packing 1)

for arm in stock flags00 flags10 flags11; do
  runner="$halo_runner"; conv7=0; conv2=0
  if [[ "$arm" == stock ]]; then runner="$stock_runner"; fi
  if [[ "$arm" == flags10 || "$arm" == flags11 ]]; then conv7=1; fi
  if [[ "$arm" == flags11 ]]; then conv2=1; fi
  "$perf_bin" stat -x, -r 5 -e "$events" -o "$output_dir/$arm.perf.csv" -- \
    env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
      HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
      taskset -c 0-7 "$runner" "${common[@]}" \
      > "$output_dir/$arm.stdout" 2> "$output_dir/$arm.stderr"
done

sha256sum "$output_dir"/*.perf.csv "$output_dir"/*.stdout "$output_dir"/*.stderr > "$output_dir/sha256sum.txt"
touch "$output_dir/PERF_COMPLETE"

