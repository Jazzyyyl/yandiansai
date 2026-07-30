#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
output_dir="$experiment/consistency"
input_bin="$project/results/ablation/ncnn_video_input_tensors.bin"
original_param="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param"
original_bin="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin"
halo_param="$project/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param"
halo_bin="$project/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin"
portable_param="$project/results/halo_conv/HC-CV12-QAT/mixed_int8_r1/halo_packed_raw.mixed_int8.ncnn.param"
portable_bin="$project/results/halo_conv/HC-CV12-QAT/mixed_int8_r1/halo_packed_raw.mixed_int8.ncnn.bin"
stock_dump="$project/build/expert_review_ncnn_stock/ncnn_dump_output"
halo_dump="$project/build/expert_review_ncnn_hc44/ncnn_dump_output"
stock_stream="$project/build/expert_review_ncnn_stock/ncnn_batch_output_stream"
halo_stream="$project/build/expert_review_ncnn_hc44/ncnn_batch_output_stream"
python_env="$project/envs/review_matrix/bin/python"
analyzer="$experiment/scripts/analyze_consistency.py"

mkdir -p "$output_dir"

common_env=(env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE)
common_args=(--input-size 640 --threads 8 --input-bin "$input_bin" --sample-index 0)

"${common_env[@]}" taskset -c 0-7 "$stock_dump" \
  --param "$original_param" --bin "$original_bin" "${common_args[@]}" \
  --packing 1 --precision fp32 \
  --out-bin "$output_dir/ncnn_stock_original_fp32.bin" \
  --out-json "$output_dir/ncnn_stock_original_fp32.json"

"${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
  taskset -c 0-7 "$halo_dump" \
  --param "$original_param" --bin "$original_bin" "${common_args[@]}" \
  --packing 1 --precision fp32 \
  --out-bin "$output_dir/ncnn_halo_runtime_original_fp32.bin" \
  --out-json "$output_dir/ncnn_halo_runtime_original_fp32.json"

for packing in 0 1; do
  "${common_env[@]}" taskset -c 0-7 "$stock_dump" \
    --param "$portable_param" --bin "$portable_bin" "${common_args[@]}" \
    --packing "$packing" --precision default \
    --out-bin "$output_dir/portable_stock_p${packing}.bin" \
    --out-json "$output_dir/portable_stock_p${packing}.json"
done

"${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD=0 HC_CV44_CONV2_OUTLINED=0 \
  taskset -c 0-7 "$halo_dump" \
  --param "$portable_param" --bin "$portable_bin" "${common_args[@]}" \
  --packing 1 --precision default \
  --out-bin "$output_dir/portable_flags00.bin" \
  --out-json "$output_dir/portable_flags00.json"

# Diagnostic only: the fused graph contains the HALO activation_type=7 sentinel,
# which stock NCNN does not implement. It is retained to prove why this arm is excluded.
"${common_env[@]}" taskset -c 0-7 "$stock_dump" \
  --param "$halo_param" --bin "$halo_bin" "${common_args[@]}" \
  --packing 1 --precision default \
  --out-bin "$output_dir/fused_stock_unsupported.bin" \
  --out-json "$output_dir/fused_stock_unsupported.json"

for arm in flags00 flags10 flags11; do
  conv7=0
  conv2=0
  if [[ "$arm" == flags10 || "$arm" == flags11 ]]; then conv7=1; fi
  if [[ "$arm" == flags11 ]]; then conv2=1; fi
  "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
    taskset -c 0-7 "$halo_dump" \
    --param "$halo_param" --bin "$halo_bin" "${common_args[@]}" \
    --packing 1 --precision default \
    --out-bin "$output_dir/fused_${arm}.bin" \
    --out-json "$output_dir/fused_${arm}.json"
done

stream_args=(--input-bin "$input_bin" --input-size 640 --threads 8 --packing 1)
"${common_env[@]}" taskset -c 0-7 "$stock_stream" \
  --param "$portable_param" --bin "$portable_bin" "${stream_args[@]}" \
  | sha256sum | awk '{print $1}' > "$output_dir/portable_stock_p1.fixed100.sha256"
"${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD=0 HC_CV44_CONV2_OUTLINED=0 \
  taskset -c 0-7 "$halo_stream" \
  --param "$portable_param" --bin "$portable_bin" "${stream_args[@]}" \
  | sha256sum | awk '{print $1}' > "$output_dir/portable_flags00.fixed100.sha256"
for arm in flags00 flags10 flags11; do
  conv7=0
  conv2=0
  if [[ "$arm" == flags10 || "$arm" == flags11 ]]; then conv7=1; fi
  if [[ "$arm" == flags11 ]]; then conv2=1; fi
  "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
    taskset -c 0-7 "$halo_stream" \
    --param "$halo_param" --bin "$halo_bin" "${stream_args[@]}" \
    | sha256sum | awk '{print $1}' > "$output_dir/fused_${arm}.fixed100.sha256"
done

"$python_env" "$analyzer" \
  --formal "$experiment/formal" \
  --consistency "$output_dir" \
  --output-json "$output_dir/report.json" \
  --output-md "$output_dir/report.md"

sha256sum "$output_dir"/*.bin "$output_dir"/*.json "$output_dir"/*.md "$output_dir"/*.fixed100.sha256 \
  > "$output_dir/sha256sum.txt"
touch "$output_dir/CONSISTENCY_COMPLETE"
