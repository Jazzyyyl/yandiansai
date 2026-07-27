#!/usr/bin/env python3
"""Report linked FFmpeg video I/O benchmark results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def speedup(base: float | None, other: float | None) -> float | None:
    if not base or not other:
        return None
    return base / other


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(data: dict[str, Any], path: Path) -> None:
    rows = []
    benches = data.get("benchmarks", {})
    base = benches.get("ffmpeg_pipe_bgr24", {})
    base_ms = base.get("mean_ms")
    for name, row in benches.items():
        out = dict(row)
        out["name"] = name
        out["speedup_vs_pipe"] = speedup(base_ms, row.get("mean_ms")) or 0.0
        rows.append(out)
    fields = [
        "name",
        "frames",
        "width",
        "height",
        "pix_fmt",
        "total_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps",
        "speedup_vs_pipe",
        "command",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(data: dict[str, Any], path: Path) -> None:
    config = data.get("config", {})
    benches = data.get("benchmarks", {})
    base = benches.get("ffmpeg_pipe_bgr24", {})
    base_ms = base.get("mean_ms")
    linked = benches.get("linked_decode_bgr24", {})
    linked_speedup = speedup(base_ms, linked.get("mean_ms"))
    gate = "pass" if linked_speedup and linked_speedup >= 1.05 else "fail"

    lines = [
        "# FFmpeg Linked Video I/O Benchmark",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
    ]
    for key in ["video", "width", "height", "input_size", "resized_w", "resized_h", "max_frames"]:
        lines.append(f"| {key} | {config.get(key, '-')} |")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Path | Frames | Size | PixFmt | Mean ms | p50 ms | p95 ms | FPS | Speedup vs pipe |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in benches.items():
        sp = speedup(base_ms, row.get("mean_ms"))
        lines.append(
            f"| `{name}` | {row.get('frames', '-')} | "
            f"{row.get('width', '-')}x{row.get('height', '-')} | "
            f"{row.get('pix_fmt', '-')} | "
            f"{fmt(row.get('mean_ms'))} | {fmt(row.get('p50_ms'))} | "
            f"{fmt(row.get('p95_ms'))} | {fmt(row.get('fps'))} | {fmt(sp, 4)}x |"
        )
    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- Linked FFmpeg BGR24 vs pipe gate: `{gate}`.",
            "- Gate threshold: linked decode to full BGR24 must be at least 1.05x faster than the existing ffmpeg pipe path.",
            "- Resize/RGBA rows are auxiliary evidence for pairing FFmpeg with Ne10 or native preprocess.",
            "- This benchmark only covers video I/O and swscale cost; it does not prove COCO accuracy or NCNN inference speed.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    write_csv(data, Path(args.csv))
    write_markdown(data, Path(args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

