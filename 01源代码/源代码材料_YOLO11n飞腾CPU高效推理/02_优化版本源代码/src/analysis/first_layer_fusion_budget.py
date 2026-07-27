#!/usr/bin/env python3
"""Compute the runtime budget for fused YUV -> first Conv+SiLU -> tail subgraph."""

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


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "decision",
        "current_yuv_total_ms",
        "current_read_ms",
        "current_preprocess_ms",
        "current_inference_ms",
        "current_residual_ms",
        "tail_tap2_ms",
        "current_boundary_equiv_ms",
        "target_speedup",
        "target_total_ms",
        "allowed_fused_boundary_ms",
        "required_boundary_saving_ms",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def write_md(path: Path, report: dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# First-Layer Fusion Boundary Budget",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{row['decision']}`",
        f"- Runtime boundary: `YUV420p -> first Conv + SiLU -> blob 2`",
        f"- Target speedup over current YUV direct path: `{row['target_speedup']:.4f}x`",
        "",
        "## Budget",
        "",
        "| Metric | ms/frame |",
        "|---|---:|",
        f"| Current YUV direct total | {row['current_yuv_total_ms']:.4f} |",
        f"| Current read | {row['current_read_ms']:.4f} |",
        f"| Current preprocess | {row['current_preprocess_ms']:.4f} |",
        f"| Current inference | {row['current_inference_ms']:.4f} |",
        f"| Current residual overhead | {row['current_residual_ms']:.4f} |",
        f"| True tail subgraph from blob 2 | {row['tail_tap2_ms']:.4f} |",
        f"| Current equivalent boundary cost | {row['current_boundary_equiv_ms']:.4f} |",
        f"| Target total for gate | {row['target_total_ms']:.4f} |",
        f"| Allowed fused boundary cost | {row['allowed_fused_boundary_ms']:.4f} |",
        f"| Required boundary saving | {row['required_boundary_saving_ms']:.4f} |",
        "",
        "## Interpretation",
        "",
        "- The fused kernel must replace existing preprocess plus first-layer work; adding it on top will fail the gate.",
        "- The practical target is blob `2`, not blob `1`, because tap2 true-tail is the only boundary with a useful latency signal.",
        "- A `1.02x` E2E gate leaves a narrow but nonzero budget. If the fused boundary cannot beat this budget, K2 should stop before COCO/video gates.",
        "",
        "## Artifacts",
        "",
        f"- YUV repeat summary: `{report['inputs']['yuv_repeat_json']}`",
        f"- Tail tap2 summary: `{report['inputs']['tail_tap2_json']}`",
        f"- JSON: `{report['artifact_paths']['json']}`",
        f"- CSV: `{report['artifact_paths']['csv']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yuv-repeat-json", default="results/json/ffmpeg_yuv420p_direct_video_e2e_neon_omp8_repeat_summary.json")
    parser.add_argument("--tail-tap2-json", default="results/json/first_layer_tail_subgraph_tap2.json")
    parser.add_argument("--target-speedup", type=float, default=1.02)
    parser.add_argument("--out-json", default="results/json/first_layer_fusion_budget.json")
    parser.add_argument("--csv", default="results/raw_csv/first_layer_fusion_budget.csv")
    parser.add_argument("--md", default="docs/report/first_layer_fusion_budget.md")
    args = parser.parse_args()

    yuv = load_json(Path(args.yuv_repeat_json))
    tail = load_json(Path(args.tail_tap2_json))
    rows = yuv.get("rows", [])
    current_total = fnum(yuv.get("candidate_total_mean_ms"))
    current_read = fnum(yuv.get("candidate_read_mean_ms"))
    current_preprocess = fnum(yuv.get("candidate_preprocess_mean_ms"))
    if rows:
        current_inference = sum(fnum(r.get("candidate_inference_ms")) for r in rows) / len(rows)
    else:
        current_inference = 0.0
    current_residual = current_total - current_read - current_preprocess - current_inference
    tail_tap2 = fnum(tail.get("row", {}).get("tail_replay_mean_ms"))
    current_boundary_equiv = current_preprocess + max(0.0, current_inference - tail_tap2)
    target_total = current_total / args.target_speedup
    allowed_boundary = target_total - current_read - current_residual - tail_tap2
    required_saving = current_boundary_equiv - allowed_boundary
    decision = "proceed_to_blob2_fused_kernel_probe" if allowed_boundary > 0 and required_saving < current_boundary_equiv else "reject_budget_too_tight"

    row = {
        "decision": decision,
        "current_yuv_total_ms": current_total,
        "current_read_ms": current_read,
        "current_preprocess_ms": current_preprocess,
        "current_inference_ms": current_inference,
        "current_residual_ms": current_residual,
        "tail_tap2_ms": tail_tap2,
        "current_boundary_equiv_ms": current_boundary_equiv,
        "target_speedup": args.target_speedup,
        "target_total_ms": target_total,
        "allowed_fused_boundary_ms": allowed_boundary,
        "required_boundary_saving_ms": required_saving,
    }
    report = {
        "timestamp": time.strftime("%F %T"),
        "row": row,
        "inputs": {
            "yuv_repeat_json": args.yuv_repeat_json,
            "tail_tap2_json": args.tail_tap2_json,
        },
        "artifact_paths": {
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
    print(f"allowed_fused_boundary_ms={allowed_boundary:.4f}")
    print(f"required_boundary_saving_ms={required_saving:.4f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

