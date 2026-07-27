#!/usr/bin/env python3
"""Summarize the blob2 fused-boundary probe against the K2 budget."""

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


def classify(raw: dict[str, Any], budget: dict[str, Any], max_abs_gate: float, mean_abs_gate: float) -> str:
    chw = raw.get("chw_vs_ncnn_diff", {})
    fused = raw.get("fused_yuv_vs_ncnn_diff", {})
    if fnum(chw.get("max_abs"), 1e9) > max_abs_gate or fnum(chw.get("mean_abs"), 1e9) > mean_abs_gate:
        return "reject_weight_or_layout_mismatch"
    if fnum(fused.get("max_abs"), 1e9) > max_abs_gate or fnum(fused.get("mean_abs"), 1e9) > mean_abs_gate:
        return "reject_fused_boundary_numeric_drift"
    fused_ms = fnum(raw.get("fused_yuv_blob2", {}).get("mean_ms"))
    allowed = fnum(budget.get("row", {}).get("allowed_fused_boundary_ms"))
    if fused_ms > allowed:
        return "reject_fused_boundary_over_budget"
    return "pass_blob2_fused_boundary_probe"


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "decision",
        "fused_mean_ms",
        "allowed_fused_boundary_ms",
        "custom_chw_mean_ms",
        "chw_mean_abs",
        "chw_max_abs",
        "fused_mean_abs",
        "fused_max_abs",
        "frames",
        "threads",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# First-Layer Blob2 Fusion Probe",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{row['decision']}`",
        f"- Fused `YUV420p -> blob2` mean: `{row['fused_mean_ms']:.4f}` ms",
        f"- K2 allowed boundary budget: `{row['allowed_fused_boundary_ms']:.4f}` ms",
        "",
        "## Numeric Gate",
        "",
        "| Check | Mean abs | Max abs |",
        "|---|---:|---:|",
        f"| custom CHW conv+SiLU vs NCNN blob2 | {row['chw_mean_abs']:.8f} | {row['chw_max_abs']:.8f} |",
        f"| fused YUV conv+SiLU vs NCNN blob2 | {row['fused_mean_abs']:.8f} | {row['fused_max_abs']:.8f} |",
        "",
        "## Timing",
        "",
        "| Path | Mean ms |",
        "|---|---:|",
        f"| custom CHW -> blob2 | {row['custom_chw_mean_ms']:.4f} |",
        f"| fused YUV420p -> blob2 | {row['fused_mean_ms']:.4f} |",
        "",
        "## Interpretation",
        "",
        "- This is a boundary probe, not yet the final E2E runner.",
        "- Passing this gate means K2 can proceed to tail-subgraph E2E integration.",
        "- Failing the budget means the row-cache fused kernel needs a stronger NEON/layout rewrite before full video gates.",
        "",
        "## Artifacts",
        "",
        f"- Raw JSON: `{report['artifact_paths']['raw_json']}`",
        f"- Budget JSON: `{report['inputs']['budget_json']}`",
        f"- Summary JSON: `{report['artifact_paths']['json']}`",
        f"- CSV: `{report['artifact_paths']['csv']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", default="results/json/first_layer_blob2_fusion_probe_raw.json")
    parser.add_argument("--budget-json", default="results/json/first_layer_fusion_budget.json")
    parser.add_argument("--out-json", default="results/json/first_layer_blob2_fusion_probe.json")
    parser.add_argument("--csv", default="results/raw_csv/first_layer_blob2_fusion_probe.csv")
    parser.add_argument("--md", default="docs/report/first_layer_blob2_fusion_probe.md")
    parser.add_argument("--max-abs-gate", type=float, default=1e-4)
    parser.add_argument("--mean-abs-gate", type=float, default=1e-5)
    args = parser.parse_args()

    raw = load_json(Path(args.raw_json))
    budget = load_json(Path(args.budget_json))
    decision = classify(raw, budget, args.max_abs_gate, args.mean_abs_gate)
    chw_diff = raw.get("chw_vs_ncnn_diff", {})
    fused_diff = raw.get("fused_yuv_vs_ncnn_diff", {})
    row = {
        "decision": decision,
        "fused_mean_ms": fnum(raw.get("fused_yuv_blob2", {}).get("mean_ms")),
        "allowed_fused_boundary_ms": fnum(budget.get("row", {}).get("allowed_fused_boundary_ms")),
        "custom_chw_mean_ms": fnum(raw.get("custom_chw_blob2", {}).get("mean_ms")),
        "chw_mean_abs": fnum(chw_diff.get("mean_abs")),
        "chw_max_abs": fnum(chw_diff.get("max_abs")),
        "fused_mean_abs": fnum(fused_diff.get("mean_abs")),
        "fused_max_abs": fnum(fused_diff.get("max_abs")),
        "frames": raw.get("frames", 0),
        "threads": raw.get("threads", 0),
    }
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "row": row,
        "raw": raw,
        "budget": budget,
        "inputs": {"budget_json": args.budget_json},
        "artifact_paths": {
            "raw_json": args.raw_json,
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)
    write_md(Path(args.md), report)
    print(f"decision={decision}")
    print(f"fused_mean_ms={row['fused_mean_ms']:.4f}")
    print(f"allowed_ms={row['allowed_fused_boundary_ms']:.4f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

