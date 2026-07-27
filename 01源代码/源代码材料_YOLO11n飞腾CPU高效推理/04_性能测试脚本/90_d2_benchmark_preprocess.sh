#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SOURCE_VIDEO="${SOURCE_VIDEO:-videos/input/contest_desc_demo_150.mp4}"
IMGSZ="${IMGSZ:-640}"
MAX_FRAMES="${MAX_FRAMES:-100}"
VARIANT_LIST="${VARIANT_LIST:-current_scalar}"
WIDTH="${WIDTH:-0}"
HEIGHT="${HEIGHT:-0}"
OUT_JSON="${OUT_JSON:-results/json/d2_preprocess_benchmark.json}"
OUT_MD="${OUT_MD:-docs/report/d2_preprocess_benchmark.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
    --imgsz) IMGSZ="$2"; shift 2 ;;
    --max-frames) MAX_FRAMES="$2"; shift 2 ;;
    --variant-list) VARIANT_LIST="$2"; shift 2 ;;
    --width) WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    --json) OUT_JSON="$2"; shift 2 ;;
    --md) OUT_MD="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$WIDTH" == "0" || "$HEIGHT" == "0" ]]; then
  WIDTH="$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$SOURCE_VIDEO")"
  HEIGHT="$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$SOURCE_VIDEO")"
fi

log_cmd "build native NCNN runner with preprocess bench"
bash "$ROOT/scripts/15_build_ncnn_runner.sh"

mkdir -p "$(dirname "$OUT_JSON")" "$(dirname "$OUT_MD")"

"$PYTHON_BIN" - "$OUT_JSON" "$OUT_MD" "$ROOT/build/ncnn_runner/ncnn_preprocess_bench" \
  "$SOURCE_VIDEO" "$WIDTH" "$HEIGHT" "$IMGSZ" "$MAX_FRAMES" "$VARIANT_LIST" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

out_json = Path(sys.argv[1])
out_md = Path(sys.argv[2])
runner = sys.argv[3]
video = sys.argv[4]
width = sys.argv[5]
height = sys.argv[6]
imgsz = sys.argv[7]
max_frames = sys.argv[8]
variants = [x.strip() for x in sys.argv[9].split(",") if x.strip()]

rows = []
for variant in variants:
    cmd = [
        runner,
        "--video", video,
        "--width", width,
        "--height", height,
        "--input-size", imgsz,
        "--max-frames", max_frames,
        "--variant", variant,
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    data["command"] = " ".join(cmd)
    rows.append(data)

report = {"rows": rows}
out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# D2 Preprocess Benchmark",
    "",
    "| Variant | Frames | Input | Mean ms | p50 | p95 | Diff mean abs | Diff max abs | Checksum |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    t = row["preprocess"]
    d = row.get("diff_vs_current", {})
    lines.append(
        f"| {row['variant']} | {row['frames']} | {row['input_size']} | "
        f"{t['mean_ms']:.3f} | {t['p50_ms']:.3f} | {t['p95_ms']:.3f} | "
        f"{d.get('mean_abs', 0.0):.8f} | {d.get('max_abs', 0.0):.8f} | {row['checksum']:.6f} |"
    )
lines.extend([
    "",
    "Promotion rule: prefer a variant only when it saves at least 1.5 ms/frame or reaches 1.5x preprocess speedup without introducing material tensor drift versus `current_scalar`.",
])
out_md.write_text("\n".join(lines), encoding="utf-8")
PY

echo "d2 preprocess benchmark json: $OUT_JSON"
echo "d2 preprocess benchmark md: $OUT_MD"

