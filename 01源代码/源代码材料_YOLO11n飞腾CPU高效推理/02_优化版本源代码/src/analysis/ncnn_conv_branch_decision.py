#!/usr/bin/env python3
"""Turn convolution branch profile into the next experiment decision."""

from __future__ import annotations

import argparse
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


def decision(branches: list[dict[str, Any]]) -> dict[str, Any]:
    if not branches:
        return {
            "primary": "rerun_branch_profile",
            "reason": "No branch rows were found.",
            "next": "Check profiler patch coverage and rerun scripts/175_run_ncnn_conv_branch_profile.sh.",
        }
    top = max(branches, key=lambda row: fnum(row.get("total_ms")))
    top_branch = str(top.get("branch", ""))
    top_share = fnum(top.get("share_of_branch"))
    if "sgemm" in top_branch and top_share >= 0.40:
        return {
            "primary": "acl_fp16_top_shape_microbench",
            "secondary": "ncnn_fp16_sgemm_source_probe",
            "reject_now": ["aor_for_convolution", "openblas_general_conv_replacement"],
            "reason": f"{top_branch} dominates at {top_share * 100:.2f}% of algorithm branch time; it is FP16SA im2col/GEMM, so a convolution-capable FP16 backend is the only external-library route worth testing.",
            "next": "Build an ACL FP16 convolution microbench for the top SGEMM shapes and compare NCNN branch time vs ACL bare conv vs ACL+layout bridge.",
        }
    if "winograd" in top_branch:
        return {
            "primary": "ncnn_winograd_tile_threshold_experiment",
            "secondary": "model_structure_compute_reduction",
            "reject_now": ["openblas_general_conv_replacement", "aor_for_convolution"],
            "reason": f"{top_branch} is the largest branch, so GEMM libraries are not the first-fit optimization.",
            "next": "Experiment with NCNN Winograd tile choice and threshold selection before trying external libraries.",
        }
    if "direct" in top_branch:
        return {
            "primary": "shape_specific_direct_kernel_or_model_reduction",
            "secondary": "conv_silu_epilogue_fusion",
            "reject_now": ["openblas_general_conv_replacement", "aor_for_convolution"],
            "reason": f"{top_branch} dominates, which points to direct packed kernels rather than GEMM.",
            "next": "Try a narrow source-level patch only for the top direct shape; otherwise reduce that structure in the model.",
        }
    return {
        "primary": "manual_review",
        "reason": f"Top branch {top_branch} does not map to a predefined route.",
        "next": "Inspect top branch rows manually.",
    }


def write_md(path: Path, profile: dict[str, Any], decision_row: dict[str, Any]) -> None:
    coverage = profile.get("coverage", {})
    by_branch = profile.get("by_branch", [])
    by_shape = profile.get("by_shape", [])
    lines = [
        "# NCNN Convolution Branch Decision",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Evidence",
        "",
        f"- Algorithm branch coverage: `{fnum(coverage.get('branch_over_conv')) * 100:.2f}%` of `Convolution_arm::forward`.",
        "- All hot convolution work enters NCNN FP16 arithmetic (`fp16sa`) first; the meaningful optimization target is the inner FP16SA algorithm branch.",
        "",
        "## Branch Ranking",
        "",
        "| Rank | Branch | Calls | Total ms | Share | Shapes | Elempacks |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for i, row in enumerate(by_branch, 1):
        lines.append(
            f"| {i} | `{row.get('branch')}` | {row.get('calls')} | {fnum(row.get('total_ms')):.4f} | "
            f"{fnum(row.get('share_of_branch')) * 100:.2f}% | {row.get('shape_count')} | {row.get('elempacks')} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Primary next experiment: `{decision_row.get('primary')}`",
            f"- Secondary path: `{decision_row.get('secondary', '-')}`",
            f"- Reason: {decision_row.get('reason')}",
            f"- Next action: {decision_row.get('next')}",
        ]
    )
    reject = decision_row.get("reject_now") or []
    if reject:
        lines.append(f"- Rejected for now: `{', '.join(reject)}`")
    lines.extend(
        [
            "",
            "## Top Shapes For The Next Experiment",
            "",
            "| Rank | Branch+Shape | Calls | Total ms | Share |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for i, row in enumerate(by_shape[:12], 1):
        lines.append(
            f"| {i} | `{row.get('branch_shape')}` | {row.get('calls')} | {fnum(row.get('total_ms')):.4f} | "
            f"{fnum(row.get('share_of_branch')) * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Practical Meaning",
            "",
            "- AOR remains useful for DFL / softmax / activation fast-math, but it has no direct convolution kernel path.",
            "- OpenBLAS is not the immediate route because the dominant branch is FP16SA convolution-im2col-GEMM; a generic FP32 BLAS replacement would add conversion/layout cost.",
            "- ACL is the only external library still worth a narrow convolution test, and only as top-shape FP16 microbench before any mainline integration.",
            "- If ACL does not win after layout bridge cost, the stronger innovation path is model-structure compute reduction around the top SGEMM/high-resolution shapes.",
            "",
            "## Artifacts",
            "",
            "- Branch profile: `docs/report/ncnn_conv_branch_profile.md`",
            "- Branch summary JSON: `results/json/ncnn_conv_branch_profile_summary.json`",
            "- Decision JSON: `results/json/ncnn_conv_branch_decision.json`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-json", default="results/json/ncnn_conv_branch_profile_summary.json")
    parser.add_argument("--json", default="results/json/ncnn_conv_branch_decision.json")
    parser.add_argument("--md", default="docs/report/ncnn_conv_branch_decision.md")
    args = parser.parse_args()

    profile = load_json(Path(args.profile_json))
    decision_row = decision(profile.get("by_branch", []))
    out = {
        "timestamp": time.strftime("%F %T"),
        "profile_json": args.profile_json,
        "decision": decision_row,
        "by_branch": profile.get("by_branch", []),
        "top_shapes": profile.get("by_shape", [])[:12],
        "artifact_paths": {"json": args.json, "md": args.md},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), profile, decision_row)
    print(f"conv branch decision json: {args.json}")
    print(f"conv branch decision md: {args.md}")


if __name__ == "__main__":
    main()

