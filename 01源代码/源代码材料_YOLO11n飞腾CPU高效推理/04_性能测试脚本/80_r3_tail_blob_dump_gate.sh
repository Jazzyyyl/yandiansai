#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
FILL="${FILL:-0.01}"
BLOBS_640="${BLOBS_640:-267,301,302,303,out0}"
BLOBS_576="${BLOBS_576:-267,301,302,303,out0}"
RUN_640="${RUN_640:-1}"
RUN_576="${RUN_576:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads) THREADS="$2"; shift 2 ;;
    --packing) PACKING="$2"; shift 2 ;;
    --fill) FILL="$2"; shift 2 ;;
    --blobs-640) BLOBS_640="$2"; shift 2 ;;
    --blobs-576) BLOBS_576="$2"; shift 2 ;;
    --skip-640) RUN_640=0; shift ;;
    --skip-576) RUN_576=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

log_cmd "build NCNN runner for tail blob dumps"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

dump_profile() {
  local profile="$1"
  local size="$2"
  local param="$3"
  local bin="$4"
  local blobs="$5"
  if [[ ! -f "$param" || ! -f "$bin" ]]; then
    log_cmd "skip $profile; missing param/bin"
    return 0
  fi
  IFS=',' read -r -a blob_list <<< "$blobs"
  for blob in "${blob_list[@]}"; do
    blob="$(echo "$blob" | xargs)"
    [[ -z "$blob" ]] && continue
    safe_blob="${blob//[^A-Za-z0-9_]/_}"
    out_bin="results/ablation/r3_tail_blob_${profile}_${safe_blob}.bin"
    out_json="results/json/r3_tail_blob_dump_${profile}_${safe_blob}.json"
    log_cmd "dump tail blob profile=$profile blob=$blob"
    "$ROOT/build/ncnn_runner/ncnn_dump_output" \
      --param "$param" \
      --bin "$bin" \
      --output "$blob" \
      --out-bin "$out_bin" \
      --out-json "$out_json" \
      --input-size "$size" \
      --threads "$THREADS" \
      --packing "$PACKING" \
      --fill "$FILL"
  done
}

if [[ "$RUN_640" == "1" ]]; then
  dump_profile \
    "yolo11n_640" \
    "640" \
    "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param" \
    "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin" \
    "$BLOBS_640"
fi

if [[ "$RUN_576" == "1" ]]; then
  dump_profile \
    "yolo11n_576" \
    "576" \
    "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param" \
    "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin" \
    "$BLOBS_576"
fi

"$PYTHON_BIN" "$ROOT/src/analysis/r3_tail_blob_report.py" \
  --glob "results/json/r3_tail_blob_dump_*.json" \
  --json "results/json/r3_tail_blob_dump_summary.json" \
  --csv "results/raw_csv/r3_tail_blob_dump_summary.csv" \
  --md "docs/report/r3_tail_blob_dump_gate.md"

echo "R3 tail blob dump gate: docs/report/r3_tail_blob_dump_gate.md"

