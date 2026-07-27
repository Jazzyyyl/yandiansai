#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_video_e2e}"
PARAM="${PARAM:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin}"
VIDEO="${VIDEO:-videos/input/contest_desc_demo_150.mp4}"
WIDTH="${WIDTH:-1280}"
HEIGHT="${HEIGHT:-720}"
FPS="${FPS:-25}"
IMGSZ="${IMGSZ:-640}"
THREADS="${THREADS:-8}"
PREPROCESS_THREADS="${PREPROCESS_THREADS:-0}"
PACKING="${PACKING:-1}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
OUT_PREFIX="${OUT_PREFIX:-ffmpeg_yuv420p_direct_video_e2e_100f}"
CAND_READER="${CAND_READER:-ffmpeg_linked_yuv420p}"
CAND_PREPROCESS="${CAND_PREPROCESS:-yuv420p_direct_nearest_uv}"

BASE_JSON="${BASE_JSON:-results/json/ffmpeg_linked_precompute_video_e2e_100f.json}"
CAND_JSON="${CAND_JSON:-results/json/${OUT_PREFIX}.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/${OUT_PREFIX}.csv}"
OUT_MD="${OUT_MD:-docs/report/${OUT_PREFIX}.md}"

mkdir -p results/json results/raw_csv docs/report

COMMON=(
  --param "$PARAM"
  --bin "$BIN"
  --video "$VIDEO"
  --width "$WIDTH"
  --height "$HEIGHT"
  --fps "$FPS"
  --input-size "$IMGSZ"
  --threads "$THREADS"
  --preprocess-threads "$PREPROCESS_THREADS"
  --packing "$PACKING"
  --warmup "$WARMUP"
  --max-frames "$MAX_FRAMES"
  --conf "$CONF"
  --iou "$IOU"
  --max-keep "$MAX_KEEP"
  --draw 0
  --output-profile out0_baseline
)

if [[ ! -x "$RUNNER" ]]; then
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

"$RUNNER" "${COMMON[@]}" \
  --video-reader ffmpeg_linked \
  --preprocess-variant precompute_map_reuse_pad \
  > "$BASE_JSON"

"$RUNNER" "${COMMON[@]}" \
  --video-reader "$CAND_READER" \
  --preprocess-variant "$CAND_PREPROCESS" \
  > "$CAND_JSON"

"$PYTHON_BIN" - "$BASE_JSON" "$CAND_JSON" "$OUT_CSV" "$OUT_MD" <<'PY'
import csv
import json
import sys
import time
from pathlib import Path

base_json, cand_json, out_csv, out_md = map(Path, sys.argv[1:])
pairs = [
    ("baseline_ffmpeg_linked_precompute", base_json),
    ("candidate_yuv420p_direct_nearest", cand_json),
]
rows = []
for name, path in pairs:
    data = json.loads(path.read_text())
    timing = data["timing"]
    rows.append(
        {
            "name": name,
            "json": str(path),
            "video_reader": data.get("video_reader"),
            "preprocess_variant": data.get("preprocess_variant"),
            "frames": data.get("frames"),
            "read_ms": timing["read"]["mean_ms"],
            "preprocess_ms": timing["preprocess"]["mean_ms"],
            "inference_ms": timing["inference"]["mean_ms"],
            "decode_ms": timing["decode"]["mean_ms"],
            "nms_ms": timing["nms"]["mean_ms"],
            "total_ms": timing["total"]["mean_ms"],
            "p95_total_ms": timing["total"]["p95_ms"],
            "fps": data.get("fps_mean"),
            "mean_kept": data.get("mean_kept"),
        }
    )
base_total = float(rows[0]["total_ms"] or 0.0)
for row in rows:
    total = float(row["total_ms"] or 0.0)
    row["speedup_vs_baseline"] = base_total / total if base_total > 0.0 and total > 0.0 else 0.0

out_csv.parent.mkdir(parents=True, exist_ok=True)
with out_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

out_md.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "# YUV420p Direct Video E2E Gate",
    "",
    f"Updated: {time.strftime('%F %T')}",
    "",
    "| Candidate | Reader | Preprocess | Read ms | Pre ms | Infer ms | Total ms | P95 total | FPS | Speedup | Mean kept |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        f"| `{row['name']}` | `{row['video_reader']}` | `{row['preprocess_variant']}` | "
        f"{float(row['read_ms']):.3f} | {float(row['preprocess_ms']):.3f} | "
        f"{float(row['inference_ms']):.3f} | {float(row['total_ms']):.3f} | "
        f"{float(row['p95_total_ms']):.3f} | {float(row['fps']):.2f} | "
        f"{float(row['speedup_vs_baseline']):.4f}x | {float(row['mean_kept']):.2f} |"
    )
lines += [
    "",
    "Stage judgment:",
    "- This is an experimental no-draw benchmark path; it validates decode-output YUV420p direct sampling inside `ncnn_video_e2e`.",
    "- Promotion still requires COCO500 mAP smoke because the path intentionally changes chroma sampling relative to the BGR24 baseline.",
]
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"csv": str(out_csv), "md": str(out_md), "rows": rows}, indent=2))
PY

echo "yuv420p direct video e2e csv: $OUT_CSV"
echo "yuv420p direct video e2e md: $OUT_MD"

