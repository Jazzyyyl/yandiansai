#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT="${PROJECT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_SHORT_GATE="${RUN_SHORT_GATE:-0}"
MAX_FRAMES="${MAX_FRAMES:-30}"

cd "$PROJECT"
mkdir -p results/logs results/json

TS="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/live_demo_rehearsal_${TS}.log"
SUMMARY="results/json/live_demo_rehearsal_summary.json"

exec > >(tee -a "$LOG") 2>&1

section() {
  printf '\n===== %s =====\n' "$1"
}

require_file() {
  local path="$1"
  if [ -e "$path" ]; then
    echo "OK file: $path"
  else
    echo "MISSING file: $path"
    return 1
  fi
}

section "Live demo rehearsal"
date -Is
pwd
hostname || true
uname -a || true

section "Platform proof"
lscpu | sed -n '1,45p' || true
ARCH="$(lscpu 2>/dev/null | awk -F: '/^Architecture:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
if [ -z "${CPU_MODEL:-}" ]; then
  CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/BIOS Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
fi
echo "ARCH=${ARCH:-unknown}"
echo "CPU_MODEL=${CPU_MODEL:-unknown}"

section "Key artifacts"
require_file results/json/model_select_yolo11n_pytorch.json
require_file results/json/final_route_profiles.json
require_file results/json/final_visual_structural_qa.json || true
require_file models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param
require_file models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin
require_file models/ncnn/yolo11n_ultralytics_ncnn_model/metadata.yaml
require_file videos/output/perlevel_yuv_direct_video_output_100f_baseline.mp4
require_file videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4

section "Result numbers"
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"LOAD_FAIL {path}: {exc}")
        return {}

baseline = load("results/json/model_select_yolo11n_pytorch.json")
routes = load("results/json/final_route_profiles.json")

print("BASELINE total_ms_mean:", baseline.get("total_ms", {}).get("mean"))
print("BASELINE inference_ms_mean:", baseline.get("inference_ms", {}).get("mean"))
print("BASELINE fps_mean:", baseline.get("fps_mean"))

for key in ("accuracy_profile", "speed_profile"):
    row = routes.get(key, {})
    print(
        "ROUTE",
        key,
        "map50=", row.get("map50"),
        "map5095=", row.get("map5095"),
        "native_ms_frame=", row.get("native_ms_frame"),
        "native_fps=", row.get("native_fps"),
    )
PY

section "Video files"
ls -lh videos/output/perlevel_yuv_direct_video_output_100f_*.mp4 || true

section "Optional short gate"
if [ "$RUN_SHORT_GATE" = "1" ]; then
  echo "RUN_SHORT_GATE=1, running short output-video gate with MAX_FRAMES=${MAX_FRAMES}"
  MAX_FRAMES="$MAX_FRAMES" bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh || {
    echo "SHORT_GATE_FAILED"
    exit 2
  }
else
  echo "RUN_SHORT_GATE=0, skip runtime gate for fast现场彩排."
  echo "To run: RUN_SHORT_GATE=1 MAX_FRAMES=30 bash scripts/214_live_demo_rehearsal.sh"
fi

section "Write summary"
"$PYTHON_BIN" - <<PY
import json
import os
import platform
from pathlib import Path
from datetime import datetime

def exists(path):
    p = Path(path)
    return {"path": path, "exists": p.exists(), "size": p.stat().st_size if p.exists() and p.is_file() else None}

artifacts = [
    exists("results/json/model_select_yolo11n_pytorch.json"),
    exists("results/json/final_route_profiles.json"),
    exists("models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin"),
    exists("videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4"),
]
all_required_present = all(item["exists"] for item in artifacts)
summary = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "project": str(Path.cwd()),
    "hostname": platform.node(),
    "machine": platform.machine(),
    "architecture": "${ARCH:-}",
    "cpu_model": "${CPU_MODEL:-}",
    "run_short_gate": os.environ.get("RUN_SHORT_GATE", "0"),
    "max_frames": os.environ.get("MAX_FRAMES", ""),
    "log": "$LOG",
    "artifacts": artifacts,
    "all_required_present": all_required_present,
    "status": "pass" if all_required_present else "partial",
}
Path("$SUMMARY").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

section "Rehearsal done"
echo "LOG=$LOG"
echo "SUMMARY=$SUMMARY"

