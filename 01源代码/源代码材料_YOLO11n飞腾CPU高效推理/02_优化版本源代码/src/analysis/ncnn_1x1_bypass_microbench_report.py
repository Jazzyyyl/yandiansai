#!/usr/bin/env python3
"""Summarize the pack8 fp16 1x1 BT-bypass prototype microbench."""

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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def classify(row: dict[str, Any], gate: float) -> str:
    speedup = fnum(row.get("speedup_custom_vs_ncnn"))
    custom = fnum(row.get("custom_direct", {}).get("mean_ms"))
    ncnn = fnum(row.get("ncnn_layer", {}).get("mean_ms"))
    if custom <= 0 or ncnn <= 0:
        return "invalid_measurement"
    if speedup >= gate:
        return "promote_to_ncnn_patch_candidate"
    if speedup >= 1.0:
        return "micro_positive_below_gate"
    return "reject_direct_kernel_for_this_shape"


def overall_decision(rows: list[dict[str, Any]], gate: float) -> tuple[str, list[str]]:
    promoted = [r for r in rows if r["decision"] == "promote_to_ncnn_patch_candidate"]
    positives = [r for r in rows if fnum(r.get("speedup_custom_vs_ncnn")) >= 1.0]
    top = max(rows, key=lambda r: fnum(r.get("speedup_custom_vs_ncnn")), default={})
    notes = [
        f"gate={gate:.3f}",
        f"promoted_shapes={len(promoted)}",
        f"positive_shapes={len(positives)}",
        f"best_shape={top.get('name', '-')}",
        f"best_speedup={fnum(top.get('speedup_custom_vs_ncnn')):.4f}",
    ]
    if promoted:
        return "implement_ncnn_1x1_bypass_patch_for_promoted_shapes", notes
    if positives:
        return "hold_patch_tune_microkernel_or_tile_first", notes
    return "reject_current_direct_bypass_prototype", notes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "w",
        "h",
        "in_c",
        "out_c",
        "gmacs",
        "custom_mean_ms",
        "ncnn_mean_ms",
        "speedup_custom_vs_ncnn",
        "decision",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row.get("name"),
                    "w": row.get("w"),
                    "h": row.get("h"),
                    "in_c": row.get("in_c"),
                    "out_c": row.get("out_c"),
                    "gmacs": row.get("gmacs"),
                    "custom_mean_ms": row.get("custom_direct", {}).get("mean_ms"),
                    "ncnn_mean_ms": row.get("ncnn_layer", {}).get("mean_ms"),
                    "speedup_custom_vs_ncnn": row.get("speedup_custom_vs_ncnn"),
                    "decision": row.get("decision"),
                }
            )


def write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# NCNN 1x1 BT-Bypass Prototype Microbench",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`",
    ]
    for note in report["notes"]:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Shape | Conv | GMACs | Custom direct ms | NCNN layer ms | Speedup | Decision |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["rows"]:
        conv = f"{row.get('w')}x{row.get('h')} {row.get('in_c')}->{row.get('out_c')}"
        custom = fnum(row.get("custom_direct", {}).get("mean_ms"))
        ncnn = fnum(row.get("ncnn_layer", {}).get("mean_ms"))
        speedup = fnum(row.get("speedup_custom_vs_ncnn"))
        lines.append(
            f"| `{row.get('name')}` | {conv} | {fnum(row.get('gmacs')):.4f} | "
            f"{custom:.4f} | {ncnn:.4f} | {speedup:.4f}x | `{row.get('decision')}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This is a narrow prototype for `pack8 + fp16sa + 1x1s1d1`, designed to test whether avoiding `BT_tile` is worth a real NCNN patch.",
            "- A promoted result means the next step is integrating the idea into NCNN and rerunning tensor/video E2E gates.",
            "- A rejected result means NCNN's existing 1x1 packing/GEMM path is already stronger than this direct prototype, and the work should pivot to tile tuning or model-structure reduction.",
            "",
            "## Artifacts",
            "",
            f"- Raw JSON: `{report['artifact_paths']['raw_json']}`",
            f"- Summary JSON: `{report['artifact_paths']['json']}`",
            f"- CSV: `{report['artifact_paths']['csv']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", default="results/json/ncnn_1x1_bypass_microbench_raw.json")
    parser.add_argument("--out-json", default="results/json/ncnn_1x1_bypass_microbench.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_1x1_bypass_microbench.csv")
    parser.add_argument("--md", default="docs/report/ncnn_1x1_bypass_microbench.md")
    parser.add_argument("--gate", type=float, default=1.05)
    args = parser.parse_args()

    raw = load_json(Path(args.raw_json))
    rows = raw.get("rows", [])
    for row in rows:
        row["decision"] = classify(row, args.gate)
    rows = sorted(rows, key=lambda r: fnum(r.get("speedup_custom_vs_ncnn")), reverse=True)
    decision, notes = overall_decision(rows, args.gate)
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "notes": notes,
        "raw": raw,
        "rows": rows,
        "artifact_paths": {"raw_json": args.raw_json, "json": args.out_json, "csv": args.csv, "md": args.md},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"decision={decision}")
    print(f"json={args.out_json}")
    print(f"csv={args.csv}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

