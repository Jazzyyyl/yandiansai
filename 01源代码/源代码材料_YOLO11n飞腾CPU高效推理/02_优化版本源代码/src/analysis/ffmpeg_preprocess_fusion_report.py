#!/usr/bin/env python3
"""Report FFmpeg decode-resize-preprocess fusion benchmark results."""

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


def bench_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    benches = data.get("benchmarks", {})
    base = benches.get("linked_full_bgr_precompute_chw", {})
    base_ms = base.get("mean_ms")
    rows: list[dict[str, Any]] = []
    for name, row in benches.items():
        out = dict(row)
        out["name"] = name
        out["speedup_vs_full_bgr"] = speedup(base_ms, row.get("mean_ms")) or 0.0
        rows.append(out)
    return rows


def write_csv(data: dict[str, Any], path: Path) -> None:
    fields = [
        "name",
        "frames",
        "width",
        "height",
        "total_ms",
        "total_per_frame_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps",
        "speedup_vs_full_bgr",
        "max_abs_diff",
        "mean_abs_diff",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(bench_rows(data))


def write_markdown(data: dict[str, Any], path: Path) -> None:
    config = data.get("config", {})
    benches = data.get("benchmarks", {})
    base = benches.get("linked_full_bgr_precompute_chw", {})
    candidates: list[tuple[str, dict[str, Any], float | None, bool, bool]] = []
    for name, row in benches.items():
        if name == "linked_full_bgr_precompute_chw":
            continue
        row_speedup = speedup(base.get("mean_ms"), row.get("mean_ms"))
        max_diff = float(row.get("max_abs_diff", 999.0) or 999.0)
        mean_diff = float(row.get("mean_abs_diff", 999.0) or 999.0)
        speed_gate = bool(row_speedup and row_speedup >= 1.05)
        diff_gate = max_diff <= 0.02 and mean_diff <= 0.005
        candidates.append((name, row, row_speedup, speed_gate, diff_gate))
    passing = [item for item in candidates if item[3] and item[4]]
    best = max(passing, key=lambda item: item[2] or 0.0) if passing else None
    gate = "pass" if best else "fail"

    lines = [
        "# FFmpeg Decode-Preprocess Fusion Benchmark",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
    ]
    for key in ["video", "width", "height", "input_size", "new_w", "new_h", "left", "top", "max_frames"]:
        lines.append(f"| {key} | {config.get(key, '-')} |")

    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Path | Frames | Size | Mean ms | p50 ms | p95 ms | FPS | Speedup | Max abs diff | Mean abs diff |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in bench_rows(data):
        lines.append(
            f"| `{row.get('name')}` | {row.get('frames', '-')} | "
            f"{row.get('width', '-')}x{row.get('height', '-')} | "
            f"{fmt(row.get('mean_ms'))} | {fmt(row.get('p50_ms'))} | "
            f"{fmt(row.get('p95_ms'))} | {fmt(row.get('fps'))} | "
            f"{fmt(row.get('speedup_vs_full_bgr'), 4)}x | "
            f"{fmt(row.get('max_abs_diff'), 6)} | {fmt(row.get('mean_abs_diff'), 6)} |"
        )

    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- Fusion microbench gate: `{gate}`.",
            "- Speed gate threshold is >=1.05x vs `linked_full_bgr_precompute_chw`.",
            "- Tensor diff gate is max_abs <=0.02 and mean_abs <=0.005.",
            f"- Best passing candidate: `{best[0] if best else '<none>'}`.",
            "- A pass here only promotes the idea to video E2E and COCO smoke validation; it does not by itself prove final accuracy.",
            "- The fused path uses FFmpeg swscale resize, so its interpolation can differ from the current hand-written bilinear preprocessing.",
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

