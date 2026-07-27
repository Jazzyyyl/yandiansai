#!/usr/bin/env python3
"""Summarize the NCNN Winograd63 input transform-pack fusion prototype."""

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
        return int(float(value))
    except Exception:
        return default


def classify(row: dict[str, Any], gate: float, err_gate: float) -> str:
    base = fnum(row.get("baseline_transform_pack", {}).get("mean_ms"))
    scatter = fnum(row.get("fused_scatter", {}).get("mean_ms"))
    blocked = fnum(row.get("blocked_local_pack", {}).get("mean_ms"))
    if base <= 0 or scatter <= 0 or blocked <= 0:
        return "invalid_measurement"
    candidates: list[tuple[str, float, float]] = [
        ("fused_scatter", fnum(row.get("speedup_fused_vs_baseline")), fnum(row.get("max_abs_error"))),
        ("blocked_local_pack", fnum(row.get("speedup_blocked_vs_baseline")), fnum(row.get("blocked_max_abs_error"))),
    ]
    valid = [(name, speedup) for name, speedup, err in candidates if err <= err_gate]
    if not valid:
        return "reject_layout_mismatch"
    best_name, speedup = max(valid, key=lambda item: item[1])
    row["best_candidate"] = best_name
    row["best_speedup_vs_baseline"] = speedup
    if speedup >= gate:
        return "promote_to_vectorized_fused_pack_patch"
    if speedup >= 1.0:
        return "positive_but_needs_mainline_gate"
    return "reject_current_fusion_prototypes"


def overall_decision(rows: list[dict[str, Any]], gate: float) -> tuple[str, list[str]]:
    promoted = [r for r in rows if r["decision"] == "promote_to_vectorized_fused_pack_patch"]
    positive = [r for r in rows if fnum(r.get("best_speedup_vs_baseline")) >= 1.0 and r["decision"] != "reject_layout_mismatch"]
    valid = [r for r in rows if r["decision"] != "reject_layout_mismatch"]
    top = max(valid, key=lambda r: fnum(r.get("best_speedup_vs_baseline")), default={})
    notes = [
        f"gate={gate:.3f}",
        f"valid_shapes={len(valid)}",
        f"positive_shapes={len(positive)}",
        f"promoted_shapes={len(promoted)}",
        f"best_shape={top.get('name', '-')}",
        f"best_candidate={top.get('best_candidate', '-')}",
        f"best_speedup={fnum(top.get('best_speedup_vs_baseline')):.4f}",
    ]
    if promoted:
        return "implement_ncnn_winograd_direct_bt_vector_patch", notes
    if positive:
        return "continue_with_vectorized_direct_bt_store_design", notes
    if valid:
        return "hold_fusion_prioritize_winograd_gemm_or_model_structure", notes
    return "fix_layout_mapping_before_performance_decision", notes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "w",
        "h",
        "in_c",
        "max_jj",
        "max_kk",
        "b_tile_mbytes",
        "baseline_mean_ms",
        "scatter_mean_ms",
        "blocked_mean_ms",
        "speedup_fused_vs_baseline",
        "speedup_blocked_vs_baseline",
        "best_candidate",
        "best_speedup_vs_baseline",
        "max_abs_error",
        "mean_abs_error",
        "mismatches_gt_0",
        "blocked_max_abs_error",
        "blocked_mean_abs_error",
        "blocked_mismatches_gt_0",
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
                    "max_jj": row.get("max_jj"),
                    "max_kk": row.get("max_kk"),
                    "b_tile_mbytes": row.get("b_tile_mbytes"),
                    "baseline_mean_ms": row.get("baseline_transform_pack", {}).get("mean_ms"),
                    "scatter_mean_ms": row.get("fused_scatter", {}).get("mean_ms"),
                    "blocked_mean_ms": row.get("blocked_local_pack", {}).get("mean_ms"),
                    "speedup_fused_vs_baseline": row.get("speedup_fused_vs_baseline"),
                    "speedup_blocked_vs_baseline": row.get("speedup_blocked_vs_baseline"),
                    "best_candidate": row.get("best_candidate"),
                    "best_speedup_vs_baseline": row.get("best_speedup_vs_baseline"),
                    "max_abs_error": row.get("max_abs_error"),
                    "mean_abs_error": row.get("mean_abs_error"),
                    "mismatches_gt_0": row.get("mismatches_gt_0"),
                    "blocked_max_abs_error": row.get("blocked_max_abs_error"),
                    "blocked_mean_abs_error": row.get("blocked_mean_abs_error"),
                    "blocked_mismatches_gt_0": row.get("blocked_mismatches_gt_0"),
                    "decision": row.get("decision"),
                }
            )


def write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# NCNN Winograd63 Input Transform-Pack Fusion Microbench",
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
            "| Shape | Input | N/K | B tile MB | Baseline ms | Scatter ms/speed | Blocked ms/speed | Best | Error | Decision |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for row in report["rows"]:
        base = fnum(row.get("baseline_transform_pack", {}).get("mean_ms"))
        fused = fnum(row.get("fused_scatter", {}).get("mean_ms"))
        blocked = fnum(row.get("blocked_local_pack", {}).get("mean_ms"))
        scatter_speedup = fnum(row.get("speedup_fused_vs_baseline"))
        blocked_speedup = fnum(row.get("speedup_blocked_vs_baseline"))
        shape = f"{row.get('w')}x{row.get('h')}x{row.get('in_c')}"
        nk = f"{row.get('max_jj')}/{row.get('max_kk')}"
        err = max(fnum(row.get("max_abs_error")), fnum(row.get("blocked_max_abs_error")))
        lines.append(
            f"| `{row.get('name')}` | {shape} | {nk} | {fnum(row.get('b_tile_mbytes')):.3f} | "
            f"{base:.4f} | {fused:.4f} / {scatter_speedup:.4f}x | {blocked:.4f} / {blocked_speedup:.4f}x | "
            f"`{row.get('best_candidate')}` {fnum(row.get('best_speedup_vs_baseline')):.4f}x | {err:.6f} | `{row.get('decision')}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Baseline is NCNN's current `conv3x3s1_winograd63_transform_input_tile_fp16sa` followed by `conv3x3s1_winograd_transpose_pack_B_tile_fp16`.",
            "- Fused-scatter computes the same Winograd input transform and writes directly into the packed `BT_tile` layout through a precomputed layout map.",
            "- Blocked-local-pack computes a `jj` block, uses NEON transpose stores, and writes the packed `BT_tile` segment contiguously. It is a closer prototype for a real vectorized direct-BT store.",
            "- These prototypes intentionally favor correctness and feasibility over final NCNN integration. A positive result justifies a handwritten source patch; a negative result means NCNN's existing transform+pack path is already too strong for this branch.",
            "- This experiment is about optimizing convolution kernel input packing. AOR is not treated as a convolution acceleration library here.",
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
    parser.add_argument("--raw-json", default="results/json/ncnn_winograd_input_fusion_microbench_raw.json")
    parser.add_argument("--out-json", default="results/json/ncnn_winograd_input_fusion_microbench.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_winograd_input_fusion_microbench.csv")
    parser.add_argument("--md", default="docs/report/ncnn_winograd_input_fusion_microbench.md")
    parser.add_argument("--gate", type=float, default=1.03)
    parser.add_argument("--err-gate", type=float, default=0.0)
    args = parser.parse_args()

    raw = json.loads(Path(args.raw_json).read_text(encoding="utf-8"))
    rows = raw.get("rows", [])
    for row in rows:
        row["decision"] = classify(row, args.gate, args.err_gate)
    rows = sorted(rows, key=lambda r: fnum(r.get("best_speedup_vs_baseline")), reverse=True)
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

