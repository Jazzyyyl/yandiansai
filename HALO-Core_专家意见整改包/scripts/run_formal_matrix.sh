#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
formal="$experiment/formal"
scripts="$experiment/scripts"
python_env="$project/envs/review_matrix/bin/python"
input_bin="$project/results/ablation/ncnn_video_input_tensors.bin"
stock_runner="$project/build/expert_review_ncnn_stock/ncnn_infer_bench"
halo_runner="$project/build/expert_review_ncnn_hc44/ncnn_infer_bench"
original_param="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param"
original_bin="$project/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin"
halo_param="$project/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param"
halo_bin="$project/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin"

test ! -e "$formal/FORMAL_COMPLETE"
mkdir -p "$formal/strict" "$formal/deployment"

printf '%s  %s\n' \
  1fffc3bee983e48087e3896e606b17d327eeb2a44a46602dd7641004b4aa12fc "$experiment/protocol.json" \
  e433c50494eb3dc7ac4412c5d892351d38d74e1d3e6e1522aecb4e1c5ca5a949 "$experiment/amendment_A1.json" \
  c770e97cd5234a9712aeb745458f6632ddd45331f1b1fd246405c22fc10b9082 "$experiment/amendment_A2.json" \
  1135ca6c9bde73ac1b5a39b96c95f19ba88da7744a3cbae7d32fe6b40905f2d7 "$experiment/amendment_A3.json" \
  a86733e8ca5806e23ee04bd8dec2a06d444ffc42c6e600389a94ee28f3f8c74a "$scripts/benchmark_framework_fixed100.py" \
  eee49dfae722ab382de46e62d26530223108d964442932627ff37cac7a65ab9a "$scripts/check_formal_block.py" \
  03830890218883588b125ea403ae0f3b75b5721bb4c7b884522a12d011ad1816 "$scripts/analyze_formal_matrix.py" \
  525ba471d8d58755eb6577004c744d5c535c5458cc49287aaf56cd3f4e7c2a56 "$experiment/model_exports/yolo11n.torchscript" \
  6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a "$input_bin" \
  72c879c08ee1f4b03afa54f989bf3b69516b170771985baa3465da5b53b91c51 "$stock_runner" \
  9508de50a1ccee25130d49853495a56dbf63fb1a728d55039d3a0ada1abd9bc7 "$halo_runner" \
  226e237180f495dfc2faaa75cfd5d3fb22732b3a9647537967780527b59e5252 "$original_param" \
  78a65d1b67d0197dd1b94f79527a96a6fe7e8f8768fa03725a2f93eae6f8bb4a "$original_bin" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "$halo_param" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "$halo_bin" \
  | sha256sum --check --strict

{
  date --iso-8601=seconds
  uname -a
  LC_ALL=C lscpu
  gcc --version
  "$python_env" -c 'import onnxruntime; print("onnxruntime", onnxruntime.__version__)'
  "$python_env" -c 'import torch; print("torch", torch.__version__)'
  cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || true
  command -v perf || true
} > "$formal/host_preflight.txt"

temperature_c() {
  awk '{printf "%.3f",$1/1000.0}' /sys/class/thermal/thermal_zone0/temp
}

sample_busy() {
  local total1 idle1 total2 idle2
  read -r total1 idle1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r total2 idle2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="$total1" -v i1="$idle1" -v t2="$total2" -v i2="$idle2" 'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print 100;else printf "%.3f",100*(dt-di)/dt}'
}

admit() {
  local phase=$1 attempt=$2 arm=$3 trial busy temp
  for trial in $(seq 1 12); do
    busy=$(sample_busy)
    temp=$(temperature_c)
    printf '%s,%s,%s,%s,%s,%s\n' "$phase" "$attempt" "$arm" "$trial" "$busy" "$temp" >> "$formal/admission.csv"
    if awk -v b="$busy" -v t="$temp" 'BEGIN{exit !(b<=10.0 && t<75.0)}'; then
      return 0
    fi
    sleep 5
  done
  return 1
}

common_env=(env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE)
fixed_common=(--input-size 640 --threads 8 --warmup 10 --runs 1 --input-bin "$input_bin")

run_route() {
  local phase=$1 arm=$2 directory=$3 output="$directory/$arm.json"
  local time_log="$directory/$arm.time-v.log"
  local restart_text=${directory##*attempt}
  local restart=$((10#$restart_text))
  case "$arm" in
    pytorch)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$python_env" "$scripts/benchmark_framework_fixed100.py" \
        --engine pytorch-jit --model "$experiment/model_exports/yolo11n.torchscript" --input-bin "$input_bin" \
        --threads 8 --warmup 10 --passes 1 --validation-samples 3 --dump-first-output "$directory/$arm.first.npy" \
        --output "$output" --arm "$arm" --restart "$restart" > "$directory/$arm.stdout.log" 2> "$directory/$arm.stderr.log"
      ;;
    ort)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$python_env" "$scripts/benchmark_framework_fixed100.py" \
        --engine onnxruntime --model "$project/models/onnx/yolo11n_640.onnx" --input-bin "$input_bin" \
        --threads 8 --warmup 10 --passes 1 --validation-samples 3 --dump-first-output "$directory/$arm.first.npy" \
        --output "$output" --arm "$arm" --restart "$restart" > "$directory/$arm.stdout.log" 2> "$directory/$arm.stderr.log"
      ;;
    ncnn_stock_original)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$stock_runner" \
        --param "$original_param" --bin "$original_bin" "${fixed_common[@]}" \
        --packing 1 --fp16-packed 0 --fp16-storage 0 --fp16-arithmetic 0 --bf16-storage 0 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    halo_original)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
        taskset -c 0-7 "$halo_runner" --param "$original_param" --bin "$original_bin" "${fixed_common[@]}" \
        --packing 1 --fp16-packed 0 --fp16-storage 0 --fp16-arithmetic 0 --bf16-storage 0 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    ncnn_original_prod)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$stock_runner" \
        --param "$original_param" --bin "$original_bin" "${fixed_common[@]}" --packing 1 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    halo_stock_p0)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$stock_runner" \
        --param "$halo_param" --bin "$halo_bin" "${fixed_common[@]}" --packing 0 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    halo_stock_p1)
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" taskset -c 0-7 "$stock_runner" \
        --param "$halo_param" --bin "$halo_bin" "${fixed_common[@]}" --packing 1 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    halo_flags00|halo_flags10|halo_flags11)
      local conv7=0 conv2=0
      [ "$arm" = halo_flags10 ] && conv7=1
      [ "$arm" = halo_flags11 ] && conv7=1 && conv2=1
      /usr/bin/time -v -o "$time_log" "${common_env[@]}" HC_CV39_CONV7_SPARSE_PAD="$conv7" HC_CV44_CONV2_OUTLINED="$conv2" \
        taskset -c 0-7 "$halo_runner" --param "$halo_param" --bin "$halo_bin" "${fixed_common[@]}" --packing 1 > "$output" 2> "$directory/$arm.stderr.log"
      ;;
    *) return 2 ;;
  esac
}

run_phase() {
  local phase=$1
  shift
  local -a orders=("$@")
  local phase_dir="$formal/$phase" attempt=0 valid=0
  printf 'attempt,valid_restart,order,status,min_temperature_c,max_temperature_c,delta_c\n' > "$phase_dir/attempt_index.csv"
  while [ "$valid" -lt 5 ] && [ "$attempt" -lt 10 ]; do
    attempt=$((attempt + 1))
    local order="${orders[$((valid % ${#orders[@]}))]}"
    local directory
    directory=$(printf '%s/attempt%02d' "$phase_dir" "$attempt")
    mkdir -p "$directory"
    : > "$directory/temperatures.txt"
    local arm
    for arm in $order; do
      admit "$phase" "$attempt" "$arm"
      temperature_c >> "$directory/temperatures.txt"
      run_route "$phase" "$arm" "$directory"
      temperature_c >> "$directory/temperatures.txt"
      sleep 1
    done
    local min_temp max_temp delta status
    read -r min_temp max_temp delta < <(awk 'NR==1{min=$1;max=$1}{if($1<min)min=$1;if($1>max)max=$1}END{printf "%.3f %.3f %.3f\n",min,max,max-min}' "$directory/temperatures.txt")
    if "$python_env" "$scripts/check_formal_block.py" --dir "$directory" --temperature-delta "$delta" --arms $order; then
      status=VALID
      valid=$((valid + 1))
    else
      status=INVALID_CONTAMINATION
    fi
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$attempt" "$valid" "${order// /-}" "$status" "$min_temp" "$max_temp" "$delta" >> "$phase_dir/attempt_index.csv"
  done
  test "$valid" -eq 5
}

printf 'phase,attempt,arm,trial,busy_percent,temperature_c\n' > "$formal/admission.csv"
sleep 5
run_phase strict \
  'pytorch ort halo_original ncnn_stock_original' \
  'ort ncnn_stock_original pytorch halo_original' \
  'ncnn_stock_original halo_original ort pytorch' \
  'halo_original pytorch ncnn_stock_original ort' \
  'pytorch halo_original ort ncnn_stock_original'

run_phase deployment \
  'ncnn_original_prod halo_stock_p0 halo_stock_p1 halo_flags00 halo_flags10 halo_flags11' \
  'halo_stock_p0 halo_stock_p1 halo_flags00 halo_flags10 halo_flags11 ncnn_original_prod' \
  'halo_stock_p1 halo_flags00 halo_flags10 halo_flags11 ncnn_original_prod halo_stock_p0' \
  'halo_flags00 halo_flags10 halo_flags11 ncnn_original_prod halo_stock_p0 halo_stock_p1' \
  'halo_flags10 halo_flags11 ncnn_original_prod halo_stock_p0 halo_stock_p1 halo_flags00'

"$python_env" "$scripts/analyze_formal_matrix.py" --formal-dir "$formal"
date --iso-8601=seconds > "$formal/FORMAL_COMPLETE"
find "$formal" -type f ! -name sha256sum.txt -print0 | sort -z | xargs -0 sha256sum > "$formal/sha256sum.txt"
