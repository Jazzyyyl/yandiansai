#!/usr/bin/env python3
"""Summarize the direct 3x3 stride-2 convolution microbench."""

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


def classify(row: dict[str, Any], gate: float, max_abs_gate: float, mean_abs_gate: float) -> str:
    speedup = fnum(row.get("speedup_custom_vs_ncnn"))
    custom = fnum(row.get("custom_direct", {}).get("mean_ms"))
    ncnn = fnum(row.get("ncnn_layer", {}).get("mean_ms"))
    diff = row.get("diff_vs_ncnn", {})
    max_abs = fnum(diff.get("max_abs"))
    mean_abs = fnum(diff.get("mean_abs"))
    compared = int(diff.get("compared") or 0)
    if custom <= 0 or ncnn <= 0 or compared <= 0:
        return "invalid_measurement"
    if max_abs > max_abs_gate or mean_abs > mean_abs_gate:
        return "reject_numeric_drift"
    if speedup >= gate:
        return "promote_to_ncnn_direct3x3s2_patch_candidate"
    if speedup >= 1.0:
        return "micro_positive_below_gate"
    return "reject_custom_direct3x3s2_for_this_shape"


def overall_decision(rows: list[dict[str, Any]], gate: float) -> tuple[str, list[str]]:
    promoted = [r for r in rows if r["decision"] == "promote_to_ncnn_direct3x3s2_patch_candidate"]
    positive = [r for r in rows if fnum(r.get("speedup_custom_vs_ncnn")) >= 1.0 and not str(r.get("decision", "")).startswith("reject_numeric")]
    valid = [r for r in rows if r["decision"] != "invalid_measurement"]
    top = max(valid, key=lambda r: fnum(r.get("speedup_custom_vs_ncnn")), default={})
    notes = [
        f"gate={gate:.3f}",
        f"valid_shapes={len(valid)}",
        f"positive_shapes={len(positive)}",
        f"promoted_shapes={len(promoted)}",
        f"best_shape={top.get('name', '-')}",
        f"best_speedup={fnum(top.get('speedup_custom_vs_ncnn')):.4f}",
    ]
    if promoted:
        return "implement_ncnn_direct3x3s2_patch_for_promoted_shapes", notes
    if positive:
        return "hold_direct3x3s2_tune_before_source_patch", notes
    return "reject_current_direct3x3s2_microkernel_prioritize_structure_or_preprocess_fusion", notes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "w",
        "h",
        "out_w",
        "out_h",
        "in_c",
        "out_c",
        "pack1_input",
        "gmacs",
        "ncnn_mean_ms",
        "custom_mean_ms",
        "speedup_custom_vs_ncnn",
        "mean_abs",
        "max_abs",
        "cosine",
        "decision",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            diff = row.get("diff_vs_ncnn", {})
            writer.writerow(
                {
                    "name": row.get("name"),
                    "w": row.get("w"),
                    "h": row.get("h"),
                    "out_w": row.get("out_w"),
                    "out_h": row.get("out_h"),
                    "in_c": row.get("in_c"),
                    "out_c": row.get("out_c"),
                    "pack1_input": row.get("pack1_input"),
                    "gmacs": row.get("gmacs"),
                    "ncnn_mean_ms": row.get("ncnn_layer", {}).get("mean_ms"),
                    "custom_mean_ms": row.get("custom_direct", {}).get("mean_ms"),
                    "speedup_custom_vs_ncnn": row.get("speedup_custom_vs_ncnn"),
                    "mean_abs": diff.get("mean_abs"),
                    "max_abs": diff.get("max_abs"),
                    "cosine": diff.get("cosine"),
                    "decision": row.get("decision"),
                }
            )


def write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# NCNN Direct 3x3 Stride-2 Microbench",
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
            "| Shape | Conv | Layout | GMACs | NCNN ms | Custom ms | Speedup | mean_abs | max_abs | Decision |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["rows"]:
        conv = f"{row.get('w')}x{row.get('h')} -> {row.get('out_w')}x{row.get('out_h')} {row.get('in_c')}->{row.get('out_c')}"
        layout = "pack1to8" if row.get("pack1_input") else "pack8"
        ncnn = fnum(row.get("ncnn_layer", {}).get("mean_ms"))
        custom = fnum(row.get("custom_direct", {}).get("mean_ms"))
        speed = fnum(row.get("speedup_custom_vs_ncnn"))
        diff = row.get("diff_vs_ncnn", {})
        lines.append(
            f"| `{row.get('name')}` | {conv} | {layout} | {fnum(row.get('gmacs')):.4f} | "
            f"{ncnn:.4f} | {custom:.4f} | {speed:.4f}x | "
            f"{fnum(diff.get('mean_abs')):.6f} | {fnum(diff.get('max_abs')):.6f} | `{row.get('decision')}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This experiment targets convolution kernels themselves: `3x3/s2` downsample layers in NCNN's ARM FP16 path.",
            "- The custom kernel is intentionally narrow and uses direct NEON FMA over pack8 or pack1to8 input, so it tests whether a hand-written source-level branch can beat NCNN's current direct/SGEMM selection.",
            "- AOR is not involved here because it does not provide convolution kernels.",
            "- A promoted result means the next step is an isolated NCNN source patch and tensor/video E2E gate. A rejected result means this branch should move to model-structure reduction or preprocessing/first-layer fusion instead of a generic direct kernel rewrite.",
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
    parser.add_argument("--raw-json", default="results/json/ncnn_direct3x3s2_microbench_raw.json")
    parser.add_argument("--out-json", default="results/json/ncnn_direct3x3s2_microbench.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_direct3x3s2_microbench.csv")
    parser.add_argument("--md", default="docs/report/ncnn_direct3x3s2_microbench.md")
    parser.add_argument("--gate", type=float, default=1.08)
    parser.add_argument("--max-abs-gate", type=float, default=0.08)
    parser.add_argument("--mean-abs-gate", type=float, default=0.01)
    args = parser.parse_args()

    raw = load_json(Path(args.raw_json))
    rows = raw.get("rows", [])
    for row in rows:
        row["decision"] = classify(row, args.gate, args.max_abs_gate, args.mean_abs_gate)
    rows = sorted(rows, key=lambda r: fnum(r.get("speedup_custom_vs_ncnn")), reverse=True)
    decision, notes = overall_decision(rows, args.gate)
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "notes": notes,
        "gate": {
            "speedup": args.gate,
            "max_abs": args.max_abs_gate,
            "mean_abs": args.mean_abs_gate,
        },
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

