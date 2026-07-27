#!/usr/bin/env python3
"""Summarize shape hit counters from the custom NCNN 1x1 microkernel."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def inum(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def decision_for_row(row: dict[str, Any]) -> str:
    calls_per_run = fnum(row.get("calls_per_inference"))
    share = fnum(row.get("inference_share"))
    ms_per_run = fnum(row.get("ms_per_inference"))
    if calls_per_run <= 0:
        return "not_hit"
    if share >= 0.01 or ms_per_run >= 0.20:
        return "high_priority_expand_or_tune"
    if share >= 0.003 or ms_per_run >= 0.08:
        return "medium_priority_keep"
    return "low_priority_coverage_too_small"


def build_rows(raw: dict[str, Any], bench: dict[str, Any], runs: int) -> list[dict[str, Any]]:
    bench_mean_ms = fnum(bench.get("mean_ms"))
    input_samples = max(inum(bench.get("input_samples"), 1), 1)
    denom = max(runs * input_samples, 1)
    rows: list[dict[str, Any]] = []
    for item in raw.get("rows", []):
        calls = inum(item.get("calls"))
        total_us = fnum(item.get("total_us"))
        ms_per_inference = total_us / 1000.0 / denom
        mean_us = total_us / calls if calls > 0 else 0.0
        row = {
            "name": item.get("name", ""),
            "w": inum(item.get("w")),
            "h": inum(item.get("h")),
            "in_channels": inum(item.get("in_channels")),
            "out_channels": inum(item.get("out_channels")),
            "calls": calls,
            "calls_per_run": calls / runs if runs > 0 else 0.0,
            "calls_per_inference": calls / denom,
            "pixels": inum(item.get("pixels")),
            "pixels_per_run": inum(item.get("pixels")) / runs if runs > 0 else 0.0,
            "pixels_per_inference": inum(item.get("pixels")) / denom,
            "total_us": total_us,
            "mean_us": fnum(item.get("mean_us"), mean_us),
            "max_us": fnum(item.get("max_us")),
            "ms_per_run": total_us / 1000.0 / runs if runs > 0 else 0.0,
            "ms_per_inference": ms_per_inference,
            "inference_share": ms_per_inference / bench_mean_ms if bench_mean_ms > 0 else 0.0,
        }
        row["decision"] = decision_for_row(row)
        rows.append(row)
    rows.sort(key=lambda r: (fnum(r.get("ms_per_inference")), fnum(r.get("calls_per_inference"))), reverse=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "w",
        "h",
        "in_channels",
        "out_channels",
        "calls",
        "calls_per_run",
        "calls_per_inference",
        "pixels",
        "pixels_per_run",
        "pixels_per_inference",
        "total_us",
        "mean_us",
        "max_us",
        "ms_per_run",
        "ms_per_inference",
        "inference_share",
        "decision",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def write_md(path: Path, report: dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# NCNN 1x1 Microkernel Hit Profile",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Summary",
        "",
        f"- Bench JSON: `{report['artifacts']['bench_json']}`",
        f"- Raw hit profile: `{report['artifacts']['raw_json']}`",
        f"- Runs: `{report['runs']}`",
        f"- Input samples per run: `{report['input_samples']}`",
        f"- Candidate mean inference: `{report['bench_mean_ms']:.4f}` ms",
        f"- Microkernel total per inference: `{report['microkernel_total_ms_per_inference']:.4f}` ms",
        f"- Microkernel share of candidate inference: `{report['microkernel_inference_share'] * 100:.2f}%`",
        "",
        "## Per-Shape Hits",
        "",
        "| Rank | Shape | Calls/infer | ms/infer | Inference share | Mean us/call | Decision |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for i, row in enumerate(rows, start=1):
        shape = f"{row['w']}x{row['h']} {row['in_channels']}->{row['out_channels']}"
        lines.append(
            f"| {i} | `{shape}` | {row['calls_per_inference']:.2f} | {row['ms_per_inference']:.4f} | "
            f"{row['inference_share'] * 100:.2f}% | {row['mean_us']:.2f} | `{row['decision']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This profile measures only the custom shape-specific microkernel, not all NCNN convolution kernels.",
            "- If a shape is not hit here, it is still handled by NCNN's original SGEMM/Winograd/direct path.",
            "- The next expansion should prioritize shapes with both meaningful `ms/infer` and positive standalone microbench evidence.",
            "",
            "## Artifacts",
            "",
            f"- Summary JSON: `{report['artifacts']['json']}`",
            f"- CSV: `{report['artifacts']['csv']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", required=True)
    parser.add_argument("--bench-json", required=True)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--out-json", default="results/json/ncnn_1x1_microkernel_hit_profile.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_1x1_microkernel_hit_profile.csv")
    parser.add_argument("--md", default="docs/report/ncnn_1x1_microkernel_hit_profile.md")
    args = parser.parse_args()

    raw = load_json(Path(args.raw_json))
    bench = load_json(Path(args.bench_json))
    rows = build_rows(raw, bench, max(args.runs, 1))
    input_samples = max(inum(bench.get("input_samples"), 1), 1)
    micro_ms = sum(fnum(row.get("ms_per_inference")) for row in rows)
    bench_mean_ms = fnum(bench.get("mean_ms"))
    report = {
        "timestamp": time.strftime("%F %T"),
        "runs": args.runs,
        "input_samples": input_samples,
        "bench_mean_ms": bench_mean_ms,
        "microkernel_total_ms_per_inference": micro_ms,
        "microkernel_inference_share": micro_ms / bench_mean_ms if bench_mean_ms > 0 else 0.0,
        "raw": raw,
        "bench": bench,
        "rows": rows,
        "artifacts": {
            "raw_json": args.raw_json,
            "bench_json": args.bench_json,
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"microkernel_total_ms_per_inference={micro_ms:.4f}")
    print(f"microkernel_inference_share={report['microkernel_inference_share'] * 100:.2f}%")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

