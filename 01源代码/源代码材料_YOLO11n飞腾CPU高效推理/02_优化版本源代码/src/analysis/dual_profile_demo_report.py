from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize dual-profile demo video outputs")
    parser.add_argument("--accuracy-json", default="results/json/final_demo_accuracy_640.json")
    parser.add_argument("--speed-json", default="results/json/final_demo_speed_576.json")
    parser.add_argument("--profiles-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--accuracy-video", default="videos/output/final_demo_accuracy_640.mp4")
    parser.add_argument("--speed-video", default="videos/output/final_demo_speed_576.mp4")
    parser.add_argument("--json", default="results/json/dual_profile_demo_summary.json")
    parser.add_argument("--md", default="docs/report/dual_profile_demo.md")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return fallback
        return float(value)
    except Exception:
        return fallback


def demo_row(name: str, route: str, data: Dict[str, Any], video_path: str) -> Dict[str, Any]:
    total = data.get("total_ms", {})
    infer = data.get("inference_ms", {})
    p = Path(video_path)
    return {
        "name": name,
        "route": route,
        "json": data,
        "source": data.get("source", ""),
        "model": data.get("model", ""),
        "imgsz": int(fnum(data.get("imgsz"))),
        "frames": int(fnum(data.get("frames"))),
        "mean_total_ms": fnum(total.get("mean")),
        "p95_total_ms": fnum(total.get("p95")),
        "mean_inference_ms": fnum(infer.get("mean")),
        "fps_mean": fnum(data.get("fps_mean")),
        "last_detections": len(data.get("last_detections", []) or []),
        "video": video_path,
        "video_exists": p.exists(),
        "video_size_mb": round(p.stat().st_size / (1024 * 1024), 3) if p.exists() else 0.0,
    }


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    accuracy = demo_row(
        "accuracy_demo",
        "YOLO11n NCNN 640",
        read_json(args.accuracy_json),
        args.accuracy_video,
    )
    speed = demo_row(
        "speed_demo",
        "YOLO11n NCNN 576 size-specific",
        read_json(args.speed_json),
        args.speed_video,
    )
    speedup = (
        accuracy["mean_total_ms"] / speed["mean_total_ms"]
        if accuracy["mean_total_ms"] > 0.0 and speed["mean_total_ms"] > 0.0
        else 0.0
    )
    return {
        "timestamp": time.strftime("%F %T"),
        "profiles": read_json(args.profiles_json),
        "rows": [accuracy, speed],
        "demo_speedup_speed_vs_accuracy": speedup,
        "decision": "demo_ready" if accuracy["video_exists"] and speed["video_exists"] else "missing_video",
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Dual Profile Demo Videos",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        "- These videos are visual demonstration artifacts for the final accuracy and speed profiles.",
        "- Final accuracy evidence remains COCO val2017 full.",
        "- Final speed evidence remains native tensor E2E and the recorded video pipeline JSON/CSV.",
        "",
        "## Results",
        "",
        "| Demo | Route | ImgSz | Frames | Mean ms/frame | p95 ms | FPS | Last-frame detections | Output video | Size MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['name']} | {row['route']} | {row['imgsz']} | {row['frames']} | "
            f"{row['mean_total_ms']:.3f} | {row['p95_total_ms']:.3f} | {row['fps_mean']:.2f} | "
            f"{row['last_detections']} | `{row['video']}` | {row['video_size_mb']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Readout",
            "",
            f"- Demo decision: `{report['decision']}`.",
            f"- 576 demo speedup vs 640 demo: `{report['demo_speedup_speed_vs_accuracy']:.3f}x`.",
            "- Use `final_demo_accuracy_640.mp4` when explaining the conservative accuracy route.",
            "- Use `final_demo_speed_576.mp4` when explaining the speed-priority route.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/50_make_dual_profile_demo.sh",
            "```",
            "",
            "## Evidence",
            "",
        ]
    )
    for row in report["rows"]:
        payload = row["json"]
        lines.append(f"- {row['name']} JSON: `{payload.get('csv', '').replace('.csv', '.json')}`")
        lines.append(f"- {row['name']} CSV: `{payload.get('csv', '')}`")
        lines.append(f"- {row['name']} video: `{row['video']}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"dual demo json: {args.json}")
    print(f"dual demo md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

