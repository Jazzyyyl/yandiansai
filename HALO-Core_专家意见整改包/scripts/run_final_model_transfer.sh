#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
output_dir="$experiment/final_model_consistency"
param="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param"
model="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin"
input_bin="$project/results/ablation/ncnn_video_input_tensors.bin"
stock_dump="$project/build/expert_review_ncnn_stock/ncnn_dump_output"
halo_dump="$project/build/expert_review_ncnn_hc44/ncnn_dump_output"
stock_stream="$project/build/expert_review_ncnn_stock/ncnn_batch_output_stream"
halo_stream="$project/build/expert_review_ncnn_hc44/ncnn_batch_output_stream"

mkdir -p "$output_dir"
common_env=(env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE)
dump_args=(--param "$param" --bin "$model" --input-size 640 --threads 8 \
  --input-bin "$input_bin" --sample-index 0 --packing 1 --precision default)
stream_args=(--param "$param" --bin "$model" --input-bin "$input_bin" \
  --input-size 640 --threads 8 --packing 1)

for arm in stock flags00 flags10 flags11; do
  runner="$halo_dump"
  stream="$halo_stream"
  conv7=0
  conv2=0
  if [[ "$arm" == stock ]]; then
    runner="$stock_dump"
    stream="$stock_stream"
  fi
  if [[ "$arm" == flags10 || "$arm" == flags11 ]]; then conv7=1; fi
  if [[ "$arm" == flags11 ]]; then conv2=1; fi
  "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
    taskset -c 0-7 "$runner" "${dump_args[@]}" \
    --out-bin "$output_dir/$arm.bin" --out-json "$output_dir/$arm.json"
  "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
    taskset -c 0-7 "$stream" "${stream_args[@]}" \
    | sha256sum | awk '{print $1}' > "$output_dir/$arm.fixed100.sha256"
done

sha256sum "$output_dir"/*.bin > "$output_dir/sample0.sha256sum"
cat "$output_dir"/*.fixed100.sha256 > "$output_dir/fixed100.hashes"
if [[ $(sort -u "$output_dir/fixed100.hashes" | wc -l) -ne 1 ]]; then
  echo "fixed100 output stream mismatch" >&2
  exit 1
fi
touch "$output_dir/FINAL_MODEL_TRANSFER_PASS"

