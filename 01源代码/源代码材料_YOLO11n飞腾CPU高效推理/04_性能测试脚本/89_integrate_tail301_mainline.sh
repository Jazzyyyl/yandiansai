#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
PARAM_640="${PARAM_640:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN_640="${BIN_640:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
PARAM_576="${PARAM_576:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param}"
BIN_576="${BIN_576:-models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin}"
TENSOR_640="${TENSOR_640:-results/ablation/ncnn_video_input_tensors.bin}"
META_640="${META_640:-results/json/ncnn_video_input_tensors.json}"
TENSOR_576="${TENSOR_576:-results/ablation/ncnn_video_input_tensors_img576.bin}"
META_576="${META_576:-results/json/ncnn_video_input_tensors_img576.json}"
THREADS_LIST="${THREADS_LIST:-8}"
PACKING_LIST="${PACKING_LIST:-1}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"
PREPROCESS_VARIANT="${PREPROCESS_VARIANT:-current_scalar}"
REPORT_JSON="${REPORT_JSON:-results/json/mainline_tail301_regression.json}"
REPORT_MD="${REPORT_MD:-docs/report/mainline_tail301_integration.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --threads-list) THREADS_LIST="$2"; shift 2 ;;
    --packing-list) PACKING_LIST="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --conf) CONF="$2"; shift 2 ;;
    --iou) IOU="$2"; shift 2 ;;
    --max-keep) MAX_KEEP="$2"; shift 2 ;;
    --dfl-layout) DFL_LAYOUT="$2"; shift 2 ;;
    --preprocess-variant) PREPROCESS_VARIANT="$2"; shift 2 ;;
    --json) REPORT_JSON="$2"; shift 2 ;;
    --md) REPORT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p results/json results/raw_csv docs/report videos/output/mainline_tail301

log_cmd "build native NCNN runner with shared tail decoder"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

run_tensor() {
  local profile="$1"
  local size="$2"
  local param="$3"
  local bin="$4"
  local tensor="$5"
  local meta="$6"
  local tag="mainline_v1_${size}_${profile}_tensor"
  OUTPUT_PROFILE="$profile" DFL_LAYOUT="$DFL_LAYOUT" \
  PARAM="$param" BIN="$bin" TENSOR_BIN="$tensor" TENSOR_JSON="$meta" IMGSZ="$size" \
  THREADS_LIST="$THREADS_LIST" PACKING_LIST="$PACKING_LIST" RUNS="$RUNS" WARMUP="$WARMUP" \
  CONF="$CONF" IOU="$IOU" MAX_KEEP="$MAX_KEEP" \
  OUT_JSON="results/json/${tag}.json" \
  OUT_CSV="results/raw_csv/${tag}.csv" \
  OUT_MD="docs/report/${tag}.md" \
  bash "$ROOT/scripts/41_benchmark_native_tensor_e2e.sh"
}

run_video() {
  local profile="$1"
  local size="$2"
  local param="$3"
  local bin="$4"
  local draw="$5"
  local tag="mainline_v1_${size}_${profile}_video_draw${draw}"
  if [[ "$PREPROCESS_VARIANT" != "current_scalar" ]]; then
    tag="${tag}_${PREPROCESS_VARIANT}"
  fi
  OUTPUT_PROFILE="$profile" DFL_LAYOUT="$DFL_LAYOUT" \
  PREPROCESS_VARIANT="$PREPROCESS_VARIANT" \
  PARAM="$param" BIN="$bin" SOURCE_VIDEO="$SOURCE_VIDEO" IMGSZ="$size" \
  THREADS_LIST="$THREADS_LIST" PACKING_LIST="$PACKING_LIST" WARMUP="$WARMUP" MAX_FRAMES="$MAX_FRAMES" \
  CONF="$CONF" IOU="$IOU" MAX_KEEP="$MAX_KEEP" DRAW="$draw" \
  OUTPUT_VIDEO="videos/output/mainline_tail301/${tag}.mp4" \
  OUT_JSON="results/json/${tag}.json" \
  OUT_CSV="results/raw_csv/${tag}.csv" \
  OUT_MD="docs/report/${tag}.md" \
  bash "$ROOT/scripts/63_benchmark_native_video_e2e.sh"
}

log_cmd "run 640 tensor regression: out0 vs tail301"
run_tensor out0_baseline 640 "$PARAM_640" "$BIN_640" "$TENSOR_640" "$META_640"
run_tensor tail301_fast 640 "$PARAM_640" "$BIN_640" "$TENSOR_640" "$META_640"

if [[ -f "$PARAM_576" && -f "$BIN_576" && -f "$TENSOR_576" && -f "$META_576" ]]; then
  log_cmd "run 576 tensor regression: out0 vs tail301"
  run_tensor out0_baseline 576 "$PARAM_576" "$BIN_576" "$TENSOR_576" "$META_576"
  run_tensor tail301_fast 576 "$PARAM_576" "$BIN_576" "$TENSOR_576" "$META_576"
else
  echo "skip 576 tensor regression: missing size-specific model or tensors" >&2
fi

log_cmd "run 640 video detector/demo regression: out0 vs tail301"
run_video out0_baseline 640 "$PARAM_640" "$BIN_640" 0
run_video tail301_fast 640 "$PARAM_640" "$BIN_640" 0
run_video tail301_fast 640 "$PARAM_640" "$BIN_640" 1

"$PYTHON_BIN" - "$REPORT_JSON" "$REPORT_MD" <<'PY'
import json
import sys
from pathlib import Path

report_json = Path(sys.argv[1])
report_md = Path(sys.argv[2])
rows = []
for path in sorted(Path("results/json").glob("mainline_v1_*_*.json")):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    best = data.get("best") or {}
    if not best and data.get("rows"):
        best = min(data["rows"], key=lambda r: float(r.get("total_mean_ms", 1e18)))
    rows.append({
        "file": str(path),
        "profile": best.get("output_profile", ""),
        "output": best.get("output", ""),
        "preprocess_variant": best.get("preprocess_variant", ""),
        "input_size": best.get("input_size", ""),
        "threads": best.get("threads", ""),
        "packing": best.get("packing", ""),
        "total_ms": best.get("total_mean_ms", 0.0),
        "fps": best.get("fps_mean", 0.0),
        "mean_kept": best.get("mean_kept", 0.0),
    })

report = {
    "name": "mainline_tail301_regression",
    "rows": rows,
}
report_json.parent.mkdir(parents=True, exist_ok=True)
report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# Mainline Tail301 Integration",
    "",
    "## Regression Summary",
    "",
    "| File | Profile | Output / Preprocess | Input | Threads | Packing | Total ms | FPS | Kept |",
    "|---|---|---|---:|---:|---|---:|---:|---:|",
]
for row in rows:
    pre = row.get("preprocess_variant") or "-"
    lines.append(
        f"| `{row['file']}` | {row['profile']} | {row['output']} / {pre} | {row['input_size']} | "
        f"{row['threads']} | {row['packing']} | {float(row['total_ms'] or 0):.3f} | "
        f"{float(row['fps'] or 0):.2f} | {float(row['mean_kept'] or 0):.1f} |"
    )
lines.extend([
    "",
    "## Decision Rule",
    "",
    "- Promote `tail301_fast` as `mainline_v1_tail301` only if tensor/video speed gates pass and existing COCO gates remain valid.",
    "- Use this report as the baseline before direction 2 experiments.",
])
report_md.parent.mkdir(parents=True, exist_ok=True)
report_md.write_text("\n".join(lines), encoding="utf-8")
PY

echo "mainline tail301 regression json: $REPORT_JSON"
echo "mainline tail301 regression md: $REPORT_MD"

