#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
INPUT_BIN="${INPUT_BIN:-results/ablation/ncnn_video_input_tensors.bin}"
TAP_BLOB="${TAP_BLOB:-1}"
OUTPUT="${OUTPUT:-out0}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-3}"
RUNS="${RUNS:-10}"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/ncnn_runner}"
EXE="${EXE:-$BUILD_DIR/ncnn_intermediate_replay}"
TAIL_DIR="${TAIL_DIR:-results/ablation/first_layer_tail_subgraph/tap${TAP_BLOB}}"
GEN_JSON="${GEN_JSON:-results/json/first_layer_tail_subgraph_tap${TAP_BLOB}_generation.json}"
RAW_JSON="${RAW_JSON:-results/json/first_layer_tail_subgraph_tap${TAP_BLOB}_raw.json}"
OUT_JSON="${OUT_JSON:-results/json/first_layer_tail_subgraph_tap${TAP_BLOB}.json}"
CSV="${CSV:-results/raw_csv/first_layer_tail_subgraph_tap${TAP_BLOB}.csv}"
MD="${MD:-docs/report/first_layer_tail_subgraph_tap${TAP_BLOB}.md}"
GATE_MEAN_ABS="${GATE_MEAN_ABS:-1e-6}"
GATE_MAX_ABS="${GATE_MAX_ABS:-1e-5}"
GATE_COSINE="${GATE_COSINE:-0.999999}"

mkdir -p "$(dirname "$GEN_JSON")" "$(dirname "$RAW_JSON")" "$(dirname "$OUT_JSON")" "$(dirname "$CSV")" "$(dirname "$MD")" "$TAIL_DIR"

if [[ ! -x "$EXE" ]]; then
  log_cmd "ncnn_intermediate_replay missing; building NCNN runner"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

log_cmd "generate first-layer NCNN tail subgraph tap=$TAP_BLOB"
"$PYTHON_BIN" "$ROOT/src/analysis/ncnn_first_layer_tail_subgraph.py" \
  --param "$PARAM" \
  --bin "$BIN" \
  --tap-blob "$TAP_BLOB" \
  --output-dir "$TAIL_DIR" \
  --out-json "$GEN_JSON" >/dev/null

TAIL_PARAM="$TAIL_DIR/tail_tap${TAP_BLOB}.ncnn.param"
TAIL_BIN="$TAIL_DIR/tail_tap${TAP_BLOB}.ncnn.bin"

if [[ ! -f "$INPUT_BIN" ]]; then
  log_cmd "input tensor file not found; the replay tool will use a deterministic synthetic tensor"
  INPUT_BIN=""
fi

log_cmd "run true tail-subgraph gate tap=$TAP_BLOB threads=$THREADS runs=$RUNS"
"$EXE" \
  --param "$PARAM" \
  --bin "$BIN" \
  --tail-param "$TAIL_PARAM" \
  --tail-bin "$TAIL_BIN" \
  --tail-input "$TAP_BLOB" \
  --input-bin "$INPUT_BIN" \
  --tap-blob "$TAP_BLOB" \
  --output "$OUTPUT" \
  --input-size "$IMGSZ" \
  --threads "$THREADS" \
  --warmup "$WARMUP" \
  --runs "$RUNS" \
  --packing "$PACKING" \
  > "$RAW_JSON"

"$PYTHON_BIN" "$ROOT/src/analysis/first_layer_tail_replay_report.py" \
  --raw-json "$RAW_JSON" \
  --out-json "$OUT_JSON" \
  --csv "$CSV" \
  --md "$MD" \
  --gate-mean-abs "$GATE_MEAN_ABS" \
  --gate-max-abs "$GATE_MAX_ABS" \
  --gate-cosine "$GATE_COSINE"

echo "first-layer tail subgraph report: $MD"

