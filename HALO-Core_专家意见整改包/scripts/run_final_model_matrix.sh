#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
formal="${HALO_FORMAL_DIR:-$experiment/formal_final_model}"
scripts="$experiment/scripts"
input_bin="$project/results/ablation/ncnn_video_input_tensors.bin"
stock_runner="$project/build/expert_review_ncnn_stock/ncnn_infer_bench"
original_runner="$project/build/expert_review_ncnn_stock/ncnn_tensor_e2e"
stock_tail_runner="$experiment/build_final_tail/halo_tail_benchmark_stock"
halo_tail_runner="$experiment/build_final_tail/halo_tail_benchmark_hc44"
original_param="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param"
original_bin="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin"
final_param="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param"
final_bin="$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin"

test ! -e "$formal/FORMAL_COMPLETE"
test -e "$experiment/final_model_consistency/FINAL_MODEL_TRANSFER_PASS"
test -e "$experiment/final_default_accuracy/ACCURACY_COMPLETE"
mkdir -p "$formal/deployment"

if [[ "$formal" != "$experiment/formal_final_model" ]]; then
  printf '%s  %s\n' \
    8f42c25ebf3646f89b3c1f5fe6a5f8ee6fe1db96852c31e04358f957908aeaba "$experiment/amendment_A7.json" \
    | sha256sum --check --strict
fi

printf '%s  %s\n' \
  3836a2212de8b355eeecb0068e05f65e5e48730f2aecfcdfbb538421871ff9a9 "$experiment/amendment_A6.json" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "$input_bin" \
  53737b9dc4cf2320c53816294390492def5679a01c89124ad34fea0cf5de084d "$original_runner" \
  dda7929147cc98ee54bca4ff6cf3a2c2dd9810f9e57e91c9be38d2cf4fbceeda "$stock_tail_runner" \
  8a84e36dd97d2e7562a0415799d39e845e4ce184fbe5d8121cd2dcc75631c16d "$halo_tail_runner" \
  226e237180f495dfc2faaa75cfd5d3fb22732b3a9647537967780527b59e5252 "$original_param" \
  78a65d1b67d0197dd1b94f79527a96a6fe7e8f8768fa03725a2f93eae6f8bb4a "$original_bin" \
  7903337287c8c114795149c42f133f8c0dd23c052bffa528e30059416f3cdafb "$final_param" \
  e8357bdfb16bd8561a4b3f274c9d8ac2838b3c96f2ebcaf9c0275b060fab38fa "$final_bin" \
  | sha256sum --check --strict

temperature_c() { awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp; }
sample_busy() {
  local total1 idle1 total2 idle2
  read -r total1 idle1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r total2 idle2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="$total1" -v i1="$idle1" -v t2="$total2" -v i2="$idle2" 'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print 100;else printf "%.3f",100*(dt-di)/dt}'
}
admit() {
  local attempt=$1 arm=$2 trial busy temp
  for trial in $(seq 1 12); do
    busy=$(sample_busy); temp=$(temperature_c)
    printf '%s,%s,%s,%s,%s\n' "$attempt" "$arm" "$trial" "$busy" "$temp" >> "$formal/admission.csv"
    if awk -v b="$busy" -v t="$temp" 'BEGIN{exit !(b<=10.0 && t<75.0)}'; then return 0; fi
    sleep 5
  done
  return 1
}

common_env=(env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE)
run_arm() {
  local arm=$1 dir=$2 output="$dir/$arm.json" raw="$dir/$arm.raw.json" time_log="$dir/$arm.time-v.log"
  case "$arm" in
    ncnn_original_total)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$original_runner" \
        --param "$original_param" --bin "$original_bin" --input-bin "$input_bin" \
        --meta-json "$project/results/json/ncnn_video_input_tensors.json" --output-profile out0_baseline \
        --input-size 640 --threads 8 --packing 1 --warmup 5 --runs 1 --precision default \
        --conf 0.25 --iou 0.7 --max-keep 300 > "$raw" 2> "$dir/$arm.stderr.log"
      "$project/envs/review_matrix/bin/python" "$scripts/normalize_final_e2e.py" --kind original --input "$raw" --output "$output" ;;
    final_stock_total)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$stock_tail_runner" \
        --param "$final_param" --bin "$final_bin" --inputs "$input_bin" --output "$raw" \
        --threads 8 --packing 1 --warmup 5 --tail-repeats 5 --model-tail-repeats 1 \
        --topk 1000 --max-keep 300 --conf 0.25 --iou 0.7 --agnostic-nms 0 \
        --output-mode concat --concat-output out0 --precision default > "$dir/$arm.stdout.log" 2> "$dir/$arm.stderr.log"
      "$project/envs/review_matrix/bin/python" "$scripts/normalize_final_e2e.py" --kind halo --input "$raw" --output "$output" ;;
    final_flags00_total|final_flags10_total|final_flags11_total)
      local conv7=0 conv2=0
      [[ "$arm" == final_flags10_total || "$arm" == final_flags11_total ]] && conv7=1
      [[ "$arm" == final_flags11_total ]] && conv2=1
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
        taskset -c 0-7 "$halo_tail_runner" --param "$final_param" --bin "$final_bin" --inputs "$input_bin" --output "$raw" \
        --threads 8 --packing 1 --warmup 5 --tail-repeats 5 --model-tail-repeats 1 \
        --topk 1000 --max-keep 300 --conf 0.25 --iou 0.7 --agnostic-nms 0 \
        --output-mode concat --concat-output out0 --precision default > "$dir/$arm.stdout.log" 2> "$dir/$arm.stderr.log"
      "$project/envs/review_matrix/bin/python" "$scripts/normalize_final_e2e.py" --kind halo --input "$raw" --output "$output" ;;
    *) return 2 ;;
  esac
}

printf 'attempt,arm,trial,busy_percent,temperature_c\n' > "$formal/admission.csv"
printf 'attempt,valid_restart,order,status,min_temperature_c,max_temperature_c,delta_c\n' > "$formal/deployment/attempt_index.csv"
orders=(
  'ncnn_original_total final_stock_total final_flags00_total final_flags10_total final_flags11_total'
  'final_stock_total final_flags00_total final_flags10_total final_flags11_total ncnn_original_total'
  'final_flags00_total final_flags10_total final_flags11_total ncnn_original_total final_stock_total'
  'final_flags10_total final_flags11_total ncnn_original_total final_stock_total final_flags00_total'
  'final_flags11_total ncnn_original_total final_stock_total final_flags00_total final_flags10_total'
)
attempt=0; valid=0
while [[ $valid -lt 5 && $attempt -lt 10 ]]; do
  attempt=$((attempt + 1)); order="${orders[$valid]}"; dir=$(printf '%s/deployment/attempt%02d' "$formal" "$attempt")
  mkdir -p "$dir"; start_temp=$(temperature_c); printf '%s\n' "$start_temp" > "$dir/temperatures.txt"; block_ok=1
  for arm in $order; do
    if ! admit "$attempt" "$arm" || ! run_arm "$arm" "$dir"; then block_ok=0; break; fi
  done
  end_temp=$(temperature_c); printf '%s\n' "$end_temp" >> "$dir/temperatures.txt"
  min_temp=$(sort -n "$dir/temperatures.txt" | head -1); max_temp=$(sort -n "$dir/temperatures.txt" | tail -1)
  delta_temp=$(awk -v lo="$min_temp" -v hi="$max_temp" 'BEGIN{printf "%.3f",hi-lo}')
  status=INVALID
  if [[ $block_ok -eq 1 ]] && "$project/envs/review_matrix/bin/python" "$scripts/check_formal_block.py" \
      --dir "$dir" --arms $order --temperature-delta "$delta_temp" > "$dir/check.stdout" 2> "$dir/check.stderr"; then
    status=VALID; valid=$((valid + 1))
  fi
  printf '%s,%s,%s,%s,%s,%s,%s\n' "$attempt" "$valid" "${order// /-}" "$status" "$min_temp" "$max_temp" "$delta_temp" \
    >> "$formal/deployment/attempt_index.csv"
done
[[ $valid -eq 5 ]]

"$project/envs/review_matrix/bin/python" "$scripts/analyze_final_model_matrix.py" \
  --formal-dir "$formal" \
  --accuracy-report "$experiment/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json" \
  --strict-report "$experiment/formal/report.json" \
  --transfer-dir "$experiment/final_model_consistency"
sha256sum "$formal"/deployment/attempt*/{*.json,*.time-v.log,*.stderr.log} "$formal"/report.json "$formal"/report.md "$formal"/summary.csv \
  > "$formal/sha256sum.txt"
touch "$formal/FORMAL_COMPLETE"
