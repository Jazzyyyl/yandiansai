#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

RUNNER="${RUNNER:-build/ncnn_runner/ncnn_video_e2e}"
PARAM="${PARAM:-models/ncnn/d3/d3_perlevel_r7d2_full_dualteach_img576_ncnn_model/model.ncnn.param}"
BIN="${BIN:-models/ncnn/d3/d3_perlevel_r7d2_full_dualteach_img576_ncnn_model/model.ncnn.bin}"
VIDEO="${VIDEO:-videos/input/contest_desc_demo_150.mp4}"
WIDTH="${WIDTH:-0}"
HEIGHT="${HEIGHT:-0}"
FPS="${FPS:-0}"
IMGSZ="${IMGSZ:-576}"
THREADS="${THREADS:-8}"
PACKING="${PACKING:-1}"
PREPROCESS_THREADS="${PREPROCESS_THREADS:-8}"
WARMUP="${WARMUP:-2}"
MAX_FRAMES="${MAX_FRAMES:-100}"
CONF="${CONF:-0.25}"
IOU="${IOU:-0.45}"
MAX_KEEP="${MAX_KEEP:-300}"
DRAW="${DRAW:-0}"

OUTPUT_PROFILE="${OUTPUT_PROFILE:-perlevel_tail_fast}"
PERLEVEL_BOX_OUTPUTS="${PERLEVEL_BOX_OUTPUTS:-300,326,352}"
PERLEVEL_CLS_OUTPUTS="${PERLEVEL_CLS_OUTPUTS:-301,327,353}"
PERLEVEL_STRIDES="${PERLEVEL_STRIDES:-8,16,32}"
PERLEVEL_RP_RANGES="${PERLEVEL_RP_RANGES:-0,15,15}"
DFL_LAYOUT="${DFL_LAYOUT:-coord_bin}"
DFL_REGMAX="${DFL_REGMAX:-12}"

BASE_READER="${BASE_READER:-pipe}"
BASE_PREPROCESS="${BASE_PREPROCESS:-current_scalar}"
CAND_READER="${CAND_READER:-ffmpeg_linked_yuv420p}"
CAND_PREPROCESS="${CAND_PREPROCESS:-yuv420p_direct_nearest_uv_omp}"

OUT_PREFIX="${OUT_PREFIX:-perlevel_yuv_direct_video_gate}"
BASE_JSON="${BASE_JSON:-results/json/${OUT_PREFIX}_baseline.json}"
CAND_JSON="${CAND_JSON:-results/json/${OUT_PREFIX}_candidate.json}"
OUT_JSON="${OUT_JSON:-results/json/${OUT_PREFIX}.json}"
OUT_CSV="${OUT_CSV:-results/raw_csv/${OUT_PREFIX}.csv}"
OUT_MD="${OUT_MD:-docs/report/${OUT_PREFIX}.md}"
BASE_OUTPUT_VIDEO="${BASE_OUTPUT_VIDEO:-}"
CAND_OUTPUT_VIDEO="${CAND_OUTPUT_VIDEO:-}"

mkdir -p results/json results/raw_csv docs/report videos/output

if [[ ! -x "$RUNNER" ]]; then
  log_cmd "build native NCNN runner"
  bash "$ROOT/scripts/15_build_ncnn_runner.sh"
fi

if [[ "$WIDTH" == "0" || "$HEIGHT" == "0" || "$FPS" == "0" ]]; then
  read -r WIDTH HEIGHT FPS < <(
    ffprobe -v error -select_streams v:0 \
      -show_entries stream=width,height,avg_frame_rate,r_frame_rate \
      -of json "$VIDEO" |
    "$PYTHON_BIN" -c 'import json, sys
data=json.load(sys.stdin)
stream=(data.get("streams") or [{}])[0]
w=int(stream.get("width") or 0); h=int(stream.get("height") or 0)
rate=str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1")
if "/" in rate:
    a,b=rate.split("/",1); fps=float(a)/float(b or 1)
else:
    fps=float(rate)
print(w, h, f"{fps:.6f}")'
  )
fi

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
  --draw "$DRAW"
  --output-profile "$OUTPUT_PROFILE"
  --perlevel-box-outputs "$PERLEVEL_BOX_OUTPUTS"
  --perlevel-cls-outputs "$PERLEVEL_CLS_OUTPUTS"
  --perlevel-strides "$PERLEVEL_STRIDES"
  --perlevel-rp-ranges "$PERLEVEL_RP_RANGES"
  --dfl-layout "$DFL_LAYOUT"
  --dfl-regmax "$DFL_REGMAX"
)

log_cmd "run per-level baseline video path"
"$RUNNER" "${COMMON[@]}" \
  --video-reader "$BASE_READER" \
  --preprocess-variant "$BASE_PREPROCESS" \
  --output-video "$BASE_OUTPUT_VIDEO" \
  > "$BASE_JSON"

log_cmd "run per-level yuv420p direct video path"
"$RUNNER" "${COMMON[@]}" \
  --video-reader "$CAND_READER" \
  --preprocess-variant "$CAND_PREPROCESS" \
  --output-video "$CAND_OUTPUT_VIDEO" \
  > "$CAND_JSON"

"$PYTHON_BIN" - "$BASE_JSON" "$CAND_JSON" "$OUT_JSON" "$OUT_CSV" "$OUT_MD" <<'PY'
import csv
import json
import sys
import time
from pathlib import Path

base_json, cand_json, out_json, out_csv, out_md = map(Path, sys.argv[1:])
pairs = [
    ("baseline_perlevel", base_json),
    ("candidate_perlevel_yuv_direct", cand_json),
]

def timing(data, key, field="mean_ms"):
    return float(data.get("timing", {}).get(key, {}).get(field, 0.0) or 0.0)

rows = []
for name, path in pairs:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows.append(
        {
            "name": name,
            "json": str(path),
            "video_reader": data.get("video_reader", ""),
            "preprocess_variant": data.get("preprocess_variant", ""),
            "output_profile": data.get("output_profile", ""),
            "frames": data.get("frames", 0),
            "read_ms": timing(data, "read"),
            "preprocess_ms": timing(data, "preprocess"),
            "inference_ms": timing(data, "inference"),
            "decode_ms": timing(data, "decode"),
            "nms_ms": timing(data, "nms"),
            "draw_ms": timing(data, "draw"),
            "encode_ms": timing(data, "encode"),
            "total_ms": timing(data, "total"),
            "p95_total_ms": timing(data, "total", "p95_ms"),
            "fps": data.get("fps_mean", 0.0),
            "draw_enabled": data.get("draw", False),
            "mean_kept": data.get("mean_kept", 0.0),
            "output_video": data.get("output_video", ""),
        }
    )

base_total = float(rows[0]["total_ms"] or 0.0)
for row in rows:
    total = float(row["total_ms"] or 0.0)
    row["speedup_vs_baseline"] = base_total / total if base_total > 0.0 and total > 0.0 else 0.0

has_output = any(row.get("output_video") for row in rows)
scope = "output-video" if has_output else "no-output"
draw_enabled = bool(rows[1].get("draw_enabled"))
decision = "promote_combo_candidate" if rows[1]["speedup_vs_baseline"] >= 1.02 else "hold_combo_candidate"
report = {
    "timestamp": time.strftime("%F %T"),
    "decision": decision,
    "scope": scope,
    "draw_enabled": draw_enabled,
    "gate_speedup": 1.02,
    "baseline_json": str(base_json),
    "candidate_json": str(cand_json),
    "rows": rows,
}
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

out_csv.parent.mkdir(parents=True, exist_ok=True)
with out_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

lines = [
    "# Per-Level Tail + YUV420p Direct Video Gate",
    "",
    f"Updated: {time.strftime('%F %T')}",
    "",
    "## Decision",
    "",
    f"- Decision: `{decision}`",
    f"- Scope: `{scope}`; draw enabled: `{draw_enabled}`",
    f"- Gate: candidate speedup >= `1.020x`; measured `{rows[1]['speedup_vs_baseline']:.4f}x`",
    "",
    "## Results",
    "",
    "| Route | Reader | Preprocess | Read | Pre | Infer | Decode | NMS | Draw | Encode | Total | P95 | FPS | Speedup | Kept |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        f"| `{row['name']}` | `{row['video_reader']}` | `{row['preprocess_variant']}` | "
        f"{row['read_ms']:.3f} | {row['preprocess_ms']:.3f} | {row['inference_ms']:.3f} | "
        f"{row['decode_ms']:.3f} | {row['nms_ms']:.3f} | {row['draw_ms']:.3f} | "
        f"{row['encode_ms']:.3f} | {row['total_ms']:.3f} | {row['p95_total_ms']:.3f} | "
        f"{float(row['fps'] or 0):.2f} | {row['speedup_vs_baseline']:.4f}x | "
        f"{float(row['mean_kept'] or 0):.2f} |"
    )
lines.extend(
    [
        "",
        "## Interpretation",
        "",
        "- This gate tests whether the video input-chain optimization stacks with the per-level tail decoder.",
        "- It does not change COCO accuracy evidence; YUV direct has its own COCO smoke gate and is treated as an E2E video-path optimization.",
        "- When output videos are requested, the YUV direct path materializes a BGR frame from the same decoded AVFrame for drawing and ffmpeg encode.",
        "",
        "## Artifacts",
        "",
        f"- Baseline JSON: `{base_json}`",
        f"- Candidate JSON: `{cand_json}`",
        f"- Summary JSON: `{out_json}`",
        f"- CSV: `{out_csv}`",
    ]
)
for row in rows:
    if row.get("output_video"):
        lines.append(f"- {row['name']} output video: `{row['output_video']}`")
out_md.parent.mkdir(parents=True, exist_ok=True)
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
PY

echo "per-level yuv direct gate json: $OUT_JSON"
echo "per-level yuv direct gate csv: $OUT_CSV"
echo "per-level yuv direct gate md: $OUT_MD"

