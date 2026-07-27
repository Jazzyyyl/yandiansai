#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-576}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
RUN_VIDEO="${RUN_VIDEO:-1}"

MATH_JSON="${MATH_JSON:-results/json/aor_fast_math_microbench.json}"
MATH_MD="${MATH_MD:-docs/report/aor_fast_math_microbench.md}"
GATE_JSON="${GATE_JSON:-results/json/aor_fast_math_decode_gate.json}"
GATE_CSV="${GATE_CSV:-results/raw_csv/aor_fast_math_decode_gate.csv}"
GATE_MD="${GATE_MD:-docs/report/aor_fast_math_decode_gate.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --source-video|--video) SOURCE_VIDEO="$2"; shift 2 ;;
    --imgsz|--input-size) IMGSZ="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --run-video) RUN_VIDEO="$2"; shift 2 ;;
    --math-json) MATH_JSON="$2"; shift 2 ;;
    --math-md) MATH_MD="$2"; shift 2 ;;
    --json) GATE_JSON="$2"; shift 2 ;;
    --csv) GATE_CSV="$2"; shift 2 ;;
    --md) GATE_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p results/json results/raw_csv docs/report results/ablation videos/output

if [[ ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump input tensors for AOR fast-math gate"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --imgsz "$IMGSZ"
fi

log_cmd "build native NCNN runners with AOR fast-math hooks"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

log_cmd "run AOR/fast-math microbench"
PHYTIUM_MATH_N="${PHYTIUM_MATH_N:-262144}" \
PHYTIUM_DFL_GROUPS="${PHYTIUM_DFL_GROUPS:-32768}" \
PHYTIUM_DFL_REGMAX="${PHYTIUM_DFL_REGMAX:-12}" \
PHYTIUM_MATH_RUNS="${PHYTIUM_MATH_RUNS:-80}" \
"$ROOT/build/ncnn_runner/phytium_mathlib_microbench" > "$MATH_JSON"
"$PYTHON_BIN" "$ROOT/src/analysis/phytium_mathlib_microbench_report.py" \
  --json "$MATH_JSON" \
  --md "$MATH_MD"

BASE_ENV=(
  PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL=1
  PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS=1
  PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1
  PHYTIUM_DFL_EXP_BACKEND=exact
  PHYTIUM_SCORE_SIGMOID_BACKEND=exact
)
AOR_ENV=(
  PHYTIUM_ENABLE_ANCHOR_BLOCK4_DFL=1
  PHYTIUM_ANCHOR_BLOCK4_DFL_MIN_PASS=1
  PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1
  PHYTIUM_DFL_EXP_BACKEND=aor
  PHYTIUM_SCORE_SIGMOID_BACKEND=aor
)

PAIRS=()

run_tensor_pair() {
  local name="$1"
  local param="$2"
  local bin="$3"
  local profile="$4"
  local dfl_regmax="$5"
  local dfl_centers="$6"
  local perlevel_box="${7:-}"
  local perlevel_cls="${8:-}"
  local perlevel_strides="${9:-}"
  local perlevel_ranges="${10:-}"

  if [[ ! -f "$param" || ! -f "$bin" ]]; then
    echo "skip missing route: $name" >&2
    return 0
  fi

  local exact_json="results/json/aor_${name}_exact_tensor_e2e.json"
  local aor_json="results/json/aor_${name}_aor_tensor_e2e.json"
  local common=(
    --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e"
    --param "$param"
    --bin "$bin"
    --input-bin "$TENSOR_BIN"
    --meta-json "$TENSOR_JSON"
    --input-size "$IMGSZ"
    --output-profile "$profile"
    --dfl-layout coord_bin
    --dfl-regmax "$dfl_regmax"
    --threads-list "$THREADS"
    --packing-list "$PACKING"
    --runs "$RUNS"
    --warmup "$WARMUP"
    --conf "$CONF"
    --iou "$IOU"
    --max-keep "$MAX_KEEP"
  )
  if [[ -n "$dfl_centers" ]]; then
    common+=(--dfl-centers "$dfl_centers")
  fi
  if [[ "$profile" == "perlevel_tail_fast" ]]; then
    common+=(
      --perlevel-box-outputs "$perlevel_box"
      --perlevel-cls-outputs "$perlevel_cls"
      --perlevel-strides "$perlevel_strides"
      --perlevel-rp-ranges "$perlevel_ranges"
    )
  fi

  log_cmd "tensor exact route: $name"
  env "${BASE_ENV[@]}" "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    "${common[@]}" \
    --json "$exact_json" \
    --csv "results/raw_csv/aor_${name}_exact_tensor_e2e.csv" \
    --md "docs/report/aor_${name}_exact_tensor_e2e.md"

  log_cmd "tensor AOR route: $name"
  env "${AOR_ENV[@]}" "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    "${common[@]}" \
    --json "$aor_json" \
    --csv "results/raw_csv/aor_${name}_aor_tensor_e2e.csv" \
    --md "docs/report/aor_${name}_aor_tensor_e2e.md"

  PAIRS+=("${name}_tensor=${exact_json}=${aor_json}")
}

run_video_pair() {
  local name="$1"
  local param="$2"
  local bin="$3"
  local profile="$4"
  local dfl_regmax="$5"
  local dfl_centers="$6"
  local perlevel_box="${7:-}"
  local perlevel_cls="${8:-}"
  local perlevel_strides="${9:-}"
  local perlevel_ranges="${10:-}"

  if [[ "$RUN_VIDEO" != "1" || ! -f "$param" || ! -f "$bin" ]]; then
    return 0
  fi

  local exact_json="results/json/aor_${name}_exact_video_e2e_100f.json"
  local aor_json="results/json/aor_${name}_aor_video_e2e_100f.json"
  local common=(
    --runner "$ROOT/build/ncnn_runner/ncnn_video_e2e"
    --param "$param"
    --bin "$bin"
    --video "$SOURCE_VIDEO"
    --input-size "$IMGSZ"
    --output-profile "$profile"
    --dfl-layout coord_bin
    --dfl-regmax "$dfl_regmax"
    --threads-list "$THREADS"
    --packing-list "$PACKING"
    --warmup "$WARMUP"
    --max-frames "$MAX_FRAMES"
    --conf "$CONF"
    --iou "$IOU"
    --max-keep "$MAX_KEEP"
    --draw 0
  )
  if [[ -n "$dfl_centers" ]]; then
    common+=(--dfl-centers "$dfl_centers")
  fi
  if [[ "$profile" == "perlevel_tail_fast" ]]; then
    common+=(
      --perlevel-box-outputs "$perlevel_box"
      --perlevel-cls-outputs "$perlevel_cls"
      --perlevel-strides "$perlevel_strides"
      --perlevel-rp-ranges "$perlevel_ranges"
    )
  fi

  log_cmd "video exact route: $name"
  env "${BASE_ENV[@]}" "$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
    "${common[@]}" \
    --output-video "videos/output/aor_${name}_exact_video_e2e_100f.mp4" \
    --json "$exact_json" \
    --csv "results/raw_csv/aor_${name}_exact_video_e2e_100f.csv" \
    --md "docs/report/aor_${name}_exact_video_e2e_100f.md"

  log_cmd "video AOR route: $name"
  env "${AOR_ENV[@]}" "$PYTHON_BIN" "$ROOT/src/analysis/native_video_e2e_matrix.py" \
    "${common[@]}" \
    --output-video "videos/output/aor_${name}_aor_video_e2e_100f.mp4" \
    --json "$aor_json" \
    --csv "results/raw_csv/aor_${name}_aor_video_e2e_100f.csv" \
    --md "docs/report/aor_${name}_aor_video_e2e_100f.md"

  PAIRS+=("${name}_video=${exact_json}=${aor_json}")
}

run_route() {
  local name="$1"
  local param="$2"
  local bin="$3"
  local profile="$4"
  local regmax="$5"
  local centers="$6"
  local perlevel_box="${7:-}"
  local perlevel_cls="${8:-}"
  local perlevel_strides="${9:-}"
  local perlevel_ranges="${10:-}"
  run_tensor_pair "$name" "$param" "$bin" "$profile" "$regmax" "$centers" "$perlevel_box" "$perlevel_cls" "$perlevel_strides" "$perlevel_ranges"
  run_video_pair "$name" "$param" "$bin" "$profile" "$regmax" "$centers" "$perlevel_box" "$perlevel_cls" "$perlevel_strides" "$perlevel_ranges"
}

run_route \
  "decodeaware9_traincenters" \
  "models/ncnn/d3/d3_decodeaware9_centerpatched_traincenters_img576_ncnn_model/model.ncnn.param" \
  "models/ncnn/d3/d3_decodeaware9_centerpatched_traincenters_img576_ncnn_model/model.ncnn.bin" \
  "tail301_fast" \
  "12" \
  "0 1 2 3 4 5 6 7 8 9 12 15"

run_route \
  "regmax10_train_like" \
  "models/ncnn/d3/d3_regmax10_r10_train_like_kdv2_e5ft10_img576_ncnn_model/model.ncnn.param" \
  "models/ncnn/d3/d3_regmax10_r10_train_like_kdv2_e5ft10_img576_ncnn_model/model.ncnn.bin" \
  "tail301_fast" \
  "10" \
  "0 1 2 3 4 5 6 7 10 15"

run_route \
  "perlevel_all12_clean" \
  "models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param" \
  "models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin" \
  "perlevel_tail_fast" \
  "12" \
  "" \
  "300,326,352" \
  "301,327,353" \
  "8,16,32" \
  "0,15,15"

PAIR_ARGS=()
for pair in "${PAIRS[@]}"; do
  PAIR_ARGS+=(--pair "$pair")
done

log_cmd "summarize AOR fast-math decode gate"
"$PYTHON_BIN" "$ROOT/src/analysis/aor_fast_math_gate_report.py" \
  --microbench-json "$MATH_JSON" \
  "${PAIR_ARGS[@]}" \
  --json "$GATE_JSON" \
  --csv "$GATE_CSV" \
  --md "$GATE_MD"

echo "AOR fast-math microbench: $MATH_MD"
echo "AOR fast-math decode gate: $GATE_MD"

