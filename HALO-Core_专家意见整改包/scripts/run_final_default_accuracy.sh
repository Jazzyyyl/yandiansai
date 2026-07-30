#!/usr/bin/env bash
set -euo pipefail

project=/home/thtf/phytium_vision_turbo
experiment="$project/results/expert_review/HC-REVIEW-R1"
output_dir="$experiment/final_default_accuracy"
report="$output_dir/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json"
predictions="$output_dir/HC-REVIEW-R1-FINAL-DEFAULT-ACC_predictions.json.gz"
log="$output_dir/HC-REVIEW-R1-FINAL-DEFAULT-ACC.log"

test ! -e "$output_dir/ACCURACY_COMPLETE"
mkdir -p "$output_dir"

printf '%s  %s\n' \
  840291cbf91d7dd1fb4650a929a9e6635163e339495754d2a924548a2c737644 "$experiment/amendment_A5.json" \
  7903337287c8c114795149c42f133f8c0dd23c052bffa528e30059416f3cdafb "$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param" \
  e8357bdfb16bd8561a4b3f274c9d8ac2838b3c96f2ebcaf9c0275b060fab38fa "$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin" \
  add6ad3c45ab82ee1507f3417414bf22df3f6237e8accad5dc0cdb81ae9eda73 "$project/datasets/coco2017/val2017.yaml" \
  e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f "$project/datasets/coco2017/annotations/instances_val2017.json" \
  | sha256sum --check --strict

env OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
  taskset -c 0-7 python3 "$project/src/halo_core/validate_ncnn_coco.py" \
  --experiment-id HC-REVIEW-R1-FINAL-DEFAULT-ACC \
  --scope "final HC-MAIN-R3 model; default NCNN deployment precision accuracy" \
  --param "$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param" \
  --bin "$project/results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin" \
  --data "$project/datasets/coco2017/val2017.yaml" \
  --annotations "$project/datasets/coco2017/annotations/instances_val2017.json" \
  --report "$report" \
  --predictions "$predictions" \
  --reference-report "$project/results/halo_core_deploy/HC-FINAL-CV-R1_report.json" \
  --imgsz 640 --threads 8 --affinity 0-7 --packing 1 --precision default \
  --conf 0.001 --iou 0.7 --topk 30000 --max-det 300 --limit 0 --progress 500 \
  --map-min 0.375 --max-map-drop 0.003 --multi-label \
  > "$log" 2>&1

sha256sum "$report" "$predictions" "$log" > "$output_dir/sha256sum.txt"
touch "$output_dir/ACCURACY_COMPLETE"
