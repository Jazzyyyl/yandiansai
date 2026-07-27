#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PRESETS_CSV="${PRESETS_CSV:-img576_m64k64_n72,img576_m64k64_n96,img576_m64k64_n108,img576_m64k64_m16,img576_m64k128_k64,img576_n576_split288,img576_n576_split192,img576_combo_a,img576_combo_b}"
APPLY_OUTPUT="${APPLY_OUTPUT:-1}"
APPLY_BLOCKED="${APPLY_BLOCKED:-1}"
WARMUP="${WARMUP:-1}"
RUNS="${RUNS:-3}"
BUILD="${BUILD:-1}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.010}"

PARAM="${PARAM:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
IMGSZ="${IMGSZ:-576}"

IFS=',' read -r -a PRESETS <<< "$PRESETS_CSV"

for preset in "${PRESETS[@]}"; do
  preset="$(echo "$preset" | xargs)"
  [[ -n "$preset" ]] || continue
  variant="gemm_${preset}"
  if [[ "$APPLY_OUTPUT" == "1" ]]; then
    variant="gemm_${preset}_output"
  fi

  echo "=== Winograd img576 tile sweep: preset=$preset variant=$variant ==="
  if [[ "$APPLY_OUTPUT" == "1" ]]; then
    VARIANT="$variant" \
    CAND_NCNN_ROOT="/home/thtf/opt/ncnn_20240410_winograd_${variant}" \
    CAND_RUNNER_BUILD="$ROOT/build/ncnn_runner_winograd_${variant}" \
    PARAM="$PARAM" \
    BIN="$BIN" \
    INPUT_BIN="$INPUT_BIN" \
    IMGSZ="$IMGSZ" \
    APPLY_BLOCKED="$APPLY_BLOCKED" \
    APPLY_TILE=1 \
    PRESET="$preset" \
    WARMUP="$WARMUP" \
    RUNS="$RUNS" \
    BUILD="$BUILD" \
    GATE_SPEEDUP="$GATE_SPEEDUP" \
    bash "$ROOT/scripts/206_run_ncnn_winograd_output_fastpath_gate.sh"
  else
    PRESET="$preset" \
    PARAM="$PARAM" \
    BIN="$BIN" \
    INPUT_BIN="$INPUT_BIN" \
    IMGSZ="$IMGSZ" \
    WARMUP="$WARMUP" \
    RUNS="$RUNS" \
    BUILD="$BUILD" \
    GATE_SPEEDUP="$GATE_SPEEDUP" \
    bash "$ROOT/scripts/204_run_ncnn_winograd_combo_gate.sh"
  fi
done

