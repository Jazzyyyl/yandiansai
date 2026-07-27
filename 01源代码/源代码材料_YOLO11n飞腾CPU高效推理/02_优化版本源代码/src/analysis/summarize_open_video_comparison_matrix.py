from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize open-video baseline-vs-optimized comparison runs.")
    parser.add_argument("--tags", required=True, help="Comma-separated scene tags.")
    parser.add_argument("--json-dir", default="results/json")
    parser.add_argument("--video-dir", default="videos/output/open_source_demo")
    parser.add_argument("--out-json", default="results/json/open_video_comparison_matrix.json")
    parser.add_argument("--out-csv", default="results/raw_csv/open_video_comparison_matrix.csv")
    parser.add_argument("--out-md", default="docs/report/open_video_comparison_matrix.md")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def metric(data: dict[str, Any], dotted: str, default: float = 0.0) -> float:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return default
        cur = cur.get(part)
    try:
        return float(cur)
    except Exception:
        return default


def main() -> None:
    args = parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    json_dir = Path(args.json_dir)
    video_dir = Path(args.video_dir)
    rows: list[dict[str, Any]] = []

    for tag in tags:
        base_json = json_dir / f"open_video_{tag}_yolo11n_pytorch_baseline.json"
        opt_json = json_dir / f"open_video_{tag}_yolo11n_ncnn640_optimized.json"
        cmp_json = json_dir / f"open_video_{tag}_baseline_vs_ncnn640_timesync.json"
        base = load_json(base_json)
        opt = load_json(opt_json)
        cmp_data = load_json(cmp_json)

        base_ms = metric(base, "total_ms.mean")
        opt_ms = metric(opt, "total_ms.mean")
        base_fps = float(base.get("fps_mean") or (1000.0 / base_ms if base_ms else 0.0)) if base else 0.0
        opt_fps = float(opt.get("fps_mean") or (1000.0 / opt_ms if opt_ms else 0.0)) if opt else 0.0
        speedup = base_ms / opt_ms if base_ms and opt_ms else 0.0
        comparison_video = video_dir / f"{tag}_yolo11n_baseline_vs_ncnn640_timesync.mp4"
        rows.append(
            {
                "tag": tag,
                "status": "pass" if comparison_video.exists() and base and opt else "missing",
                "baseline_ms": round(base_ms, 4),
                "baseline_fps": round(base_fps, 4),
                "optimized_ms": round(opt_ms, 4),
                "optimized_fps": round(opt_fps, 4),
                "speedup": round(speedup, 4),
                "frames": int(base.get("frames") or opt.get("frames") or cmp_data.get("frames_in_comparison") or 0),
                "baseline_json": str(base_json),
                "optimized_json": str(opt_json),
                "comparison_json": str(cmp_json),
                "comparison_video": str(comparison_video),
            }
        )

    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["tag"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Open Video Baseline vs Optimized Matrix",
        "",
        "This report summarizes real Phytium-side YOLO11n PyTorch baseline and YOLO11n NCNN optimized runs on multiple open videos.",
        "",
        "| Scene | Status | Baseline ms/FPS | Optimized ms/FPS | Speedup | Frames | Comparison video |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['tag']} | {row['status']} | {row['baseline_ms']:.4f} / {row['baseline_fps']:.4f} | "
            f"{row['optimized_ms']:.4f} / {row['optimized_fps']:.4f} | {row['speedup']:.4f}x | "
            f"{row['frames']} | `{row['comparison_video']}` |"
        )
    lines += [
        "",
        "Use these videos as visual evidence only. COCO val2017 full remains the accuracy evidence.",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()


