#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.bin}"
TENSOR_BIN="${TENSOR_BIN:-results/ablation/ncnn_video_input_tensors_img576.bin}"
TENSOR_JSON="${TENSOR_JSON:-results/json/ncnn_video_input_tensors_img576.json}"
SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-576}"
TENSOR_LIMIT="${TENSOR_LIMIT:-100}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-2}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
CONF_LIST="${CONF_LIST:-0.25,0.001}"
RESULT_PREFIX="${RESULT_PREFIX:-aor_topk_fusion}"
GATE_SPEEDUP="${GATE_SPEEDUP:-1.01}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --param) PARAM="$2"; shift 2 ;;
    --bin) BIN="$2"; shift 2 ;;
    --tensor-bin) TENSOR_BIN="$2"; shift 2 ;;
    --tensor-json) TENSOR_JSON="$2"; shift 2 ;;
    --source-video|--video) SOURCE_VIDEO="$2"; shift 2 ;;
    --imgsz|--input-size) IMGSZ="$2"; shift 2 ;;
    --tensor-limit) TENSOR_LIMIT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --conf-list) CONF_LIST="$2"; shift 2 ;;
    --result-prefix) RESULT_PREFIX="$2"; shift 2 ;;
    --gate-speedup) GATE_SPEEDUP="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p results/json results/raw_csv docs/report results/ablation videos/output

if [[ ! -f "$TENSOR_BIN" || ! -f "$TENSOR_JSON" ]]; then
  log_cmd "dump input tensors for AOR top-k fusion gate"
  "$PYTHON_BIN" "$ROOT/src/analysis/dump_ncnn_input_tensors.py" \
    --source-video "$SOURCE_VIDEO" \
    --out-bin "$TENSOR_BIN" \
    --json "$TENSOR_JSON" \
    --limit "$TENSOR_LIMIT" \
    --imgsz "$IMGSZ"
fi

log_cmd "build native NCNN runners for AOR top-k fusion gate"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

run_tensor() {
  local label="$1"
  local conf="$2"
  local out_json="$3"
  shift 3
  local out_stem="${out_json#results/json/}"
  out_stem="${out_stem%.json}"
  log_cmd "tensor $label conf=$conf"
  env "$@" "$PYTHON_BIN" "$ROOT/src/analysis/native_ncnn_e2e_matrix.py" \
    --runner "$ROOT/build/ncnn_runner/ncnn_tensor_e2e" \
    --param "$PARAM" \
    --bin "$BIN" \
    --input-bin "$TENSOR_BIN" \
    --meta-json "$TENSOR_JSON" \
    --input-size "$IMGSZ" \
    --output-profile perlevel_tail_fast \
    --dfl-layout coord_bin \
    --dfl-regmax 12 \
    --threads-list "$THREADS" \
    --packing-list "$PACKING" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    --conf "$conf" \
    --iou "$IOU" \
    --max-keep "$MAX_KEEP" \
    --perlevel-box-outputs "300,326,352" \
    --perlevel-cls-outputs "301,327,353" \
    --perlevel-strides "8,16,32" \
    --perlevel-rp-ranges "0,15,15" \
    --json "$out_json" \
    --csv "results/raw_csv/${out_stem}.csv" \
    --md "docs/report/${out_stem}.md"
}

IFS=',' read -r -a confs <<< "$CONF_LIST"
REPORT_ARGS=()
for raw_conf in "${confs[@]}"; do
  conf="$(echo "$raw_conf" | xargs)"
  [[ -z "$conf" ]] && continue
  conf_tag="${conf//./p}"
  base_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_compact_exact_tensor_e2e.json"
  run_tensor "compact_exact" "$conf" "$base_json" \
    PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
    PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=0 \
    PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
    PHYTIUM_DFL_EXP_BACKEND=exact \
    PHYTIUM_SCORE_SIGMOID_BACKEND=exact

  variants=()

  out_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_batch_aor_tensor_e2e.json"
  run_tensor "batch_aor" "$conf" "$out_json" \
    PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
    PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
    PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
    PHYTIUM_DFL_EXP_BACKEND=aor \
    PHYTIUM_SCORE_SIGMOID_BACKEND=aor
  variants+=("batch_aor=$out_json")

  out_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_batch_aor_block8_tensor_e2e.json"
  run_tensor "batch_aor_block8" "$conf" "$out_json" \
    PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
    PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
    PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
    PHYTIUM_ENABLE_ANCHOR_BLOCK8=1 \
    PHYTIUM_DFL_EXP_BACKEND=aor \
    PHYTIUM_SCORE_SIGMOID_BACKEND=aor
  variants+=("batch_aor_block8=$out_json")

  out_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_batch_aor_block16_tensor_e2e.json"
  run_tensor "batch_aor_block16" "$conf" "$out_json" \
    PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
    PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
    PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
    PHYTIUM_ENABLE_ANCHOR_BLOCK16=1 \
    PHYTIUM_DFL_EXP_BACKEND=aor \
    PHYTIUM_SCORE_SIGMOID_BACKEND=aor
  variants+=("batch_aor_block16=$out_json")

  for topk in 8 16 32; do
    out_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_batch_aor_topk${topk}_tensor_e2e.json"
    run_tensor "batch_aor_topk${topk}" "$conf" "$out_json" \
      PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
      PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
      PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
      PHYTIUM_DFL_EXP_BACKEND=aor \
      PHYTIUM_SCORE_SIGMOID_BACKEND=aor \
      PHYTIUM_PRE_DFL_TOPK="$topk"
    variants+=("batch_aor_topk${topk}=$out_json")

    out_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_batch_aor_stream_heap_topk${topk}_tensor_e2e.json"
    run_tensor "batch_aor_stream_heap_topk${topk}" "$conf" "$out_json" \
      PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1 \
      PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1 \
      PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1 \
      PHYTIUM_DFL_EXP_BACKEND=aor \
      PHYTIUM_SCORE_SIGMOID_BACKEND=aor \
      PHYTIUM_PRE_DFL_TOPK="$topk" \
      PHYTIUM_ENABLE_STREAMING_PRE_DFL_TOPK=1 \
      PHYTIUM_ENABLE_STREAMING_PRE_DFL_TOPK_HEAP=1
    variants+=("batch_aor_stream_heap_topk${topk}=$out_json")
  done

  gate_json="results/json/${RESULT_PREFIX}_conf${conf_tag}_gate.json"
  gate_csv="results/raw_csv/${RESULT_PREFIX}_conf${conf_tag}_gate.csv"
  gate_md="docs/report/${RESULT_PREFIX}_conf${conf_tag}_gate.md"
  args=(--baseline "compact_exact=$base_json")
  for item in "${variants[@]}"; do
    args+=(--variant "$item")
  done
  log_cmd "summarize AOR top-k fusion conf=$conf"
  "$PYTHON_BIN" "$ROOT/src/analysis/aor_topk_fusion_report.py" \
    "${args[@]}" \
    --gate-speedup "$GATE_SPEEDUP" \
    --json "$gate_json" \
    --csv "$gate_csv" \
    --md "$gate_md"
  REPORT_ARGS+=("$gate_json")
done

echo "AOR top-k fusion reports:"
printf '  %s\n' "${REPORT_ARGS[@]}"

