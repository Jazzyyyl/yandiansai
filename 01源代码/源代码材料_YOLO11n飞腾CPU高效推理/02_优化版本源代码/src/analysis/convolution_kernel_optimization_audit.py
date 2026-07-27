#!/usr/bin/env python3
"""Build an evidence-backed audit for convolution-kernel optimization options."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


SOURCES = [
    {
        "name": "NCNN",
        "url": "https://github.com/Tencent/ncnn",
        "evidence": "High-performance neural-network inference framework for mobile, embedded, and desktop CPU/Vulkan deployment.",
    },
    {
        "name": "Arm Compute Library",
        "url": "https://github.com/ARM-software/ComputeLibrary",
        "evidence": "Low-level ML functions optimized for Arm CPUs/GPUs; includes multiple convolution algorithms and FP32/FP16/INT8/BF16 data types.",
    },
    {
        "name": "Arm Optimized Routines",
        "url": "https://github.com/ARM-software/optimized-routines",
        "evidence": "Architecture-aware implementations of common library functions for Arm processors; useful for math hot spots, not a convolution framework.",
    },
    {
        "name": "Arm NN",
        "url": "https://github.com/ARM-software/armnn",
        "evidence": "ML inference engine using Arm Compute Library, but the project is now described by Arm as legacy and no longer actively maintained.",
    },
    {
        "name": "OpenBLAS",
        "url": "https://github.com/OpenMathLib/OpenBLAS",
        "evidence": "Optimized BLAS library; can accelerate GEMM, but convolution use requires im2col or a framework bridge.",
    },
]


def load_json(path: Path, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return fallback or {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def top_conv_rows(rows: list[dict[str, str]], limit: int = 12) -> list[dict[str, Any]]:
    conv = [row for row in rows if row.get("group") == "conv"]
    conv.sort(key=lambda row: fnum(row.get("total_ms")), reverse=True)
    out: list[dict[str, Any]] = []
    for row in conv[:limit]:
        out.append(
            {
                "tag": row.get("tag"),
                "shape": row.get("shape"),
                "elempack": row.get("elempack"),
                "calls": int(fnum(row.get("calls"))),
                "total_ms": fnum(row.get("total_ms")),
                "mean_ms": fnum(row.get("mean_ms")),
            }
        )
    return out


def library_rows(conv_option: dict[str, Any]) -> list[dict[str, Any]]:
    best = conv_option.get("best", {})
    baseline = conv_option.get("baseline", {})
    baseline_ms = fnum(baseline.get("mean_ms"))
    best_ms = fnum(best.get("mean_ms"))
    best_speedup = baseline_ms / best_ms if baseline_ms and best_ms else 0.0
    return [
        {
            "candidate": "NCNN native convolution kernels",
            "can_optimize_conv": "yes_already_mainline",
            "fit": "highest",
            "evidence": f"Native default is best in option matrix: {baseline_ms:.4f} ms; best speedup vs native={best_speedup:.4f}x.",
            "risk": "Low for option tuning; medium/high for source-level kernel patch.",
            "next_experiment": "Add branch-level timers inside Convolution_arm::forward to identify Winograd/SGEMM/Direct/FP16 path per hot shape.",
        },
        {
            "candidate": "Arm Compute Library / ACL",
            "can_optimize_conv": "possible_as_external_backend_or_microbench",
            "fit": "medium",
            "evidence": "ACL provides multiple convolution algorithms and Arm SIMD ML primitives, but integration requires tensor/layout bridge or replacing backend.",
            "risk": "High integration cost; may lose to NCNN due to data layout conversion and unsupported YOLO graph details.",
            "next_experiment": "Build a top-shape ACL convolution microbench for 3-5 hot shapes only; do not replace NCNN until microbench wins clearly.",
        },
        {
            "candidate": "OpenBLAS",
            "can_optimize_conv": "only_indirectly",
            "fit": "low",
            "evidence": "OpenBLAS accelerates BLAS/GEMM; YOLO convolution needs im2col/GEMM conversion unless a framework already does it.",
            "risk": "Extra im2col/layout memory traffic is likely harmful for high-resolution small-channel convs.",
            "next_experiment": "Only test 1x1/GEMM-like hot shapes if branch timers show NCNN SGEMM is a bottleneck and im2col cost is amortized.",
        },
        {
            "candidate": "Arm Optimized Routines / AOR",
            "can_optimize_conv": "no_direct_conv",
            "fit": "none_for_conv",
            "evidence": "AOR targets common math/library routines; previous AOR tests helped DFL/softmax but not convolution kernels.",
            "risk": "Misleading claim risk if presented as convolution acceleration.",
            "next_experiment": "Keep AOR limited to activation/DFL math kernels; do not use it as the convolution optimization route.",
        },
        {
            "candidate": "Arm NN",
            "can_optimize_conv": "possible_whole_backend",
            "fit": "low_medium",
            "evidence": "Arm NN uses ACL and supports model parsers, but is legacy/no longer actively maintained and would require backend migration.",
            "risk": "Large integration cost; parser/operator coverage and fallback can hide overhead.",
            "next_experiment": "Only consider after ACL microbench wins; otherwise do not split the mainline from NCNN.",
        },
        {
            "candidate": "Custom NEON convolution microkernel",
            "can_optimize_conv": "yes_but_narrow",
            "fit": "medium_for_specific_shapes",
            "evidence": "NCNN already uses ARM pack8/NEON paths; custom code must beat mature kernels on identified shape branches.",
            "risk": "High engineering cost and accuracy/maintenance risk.",
            "next_experiment": "Only write a kernel for one branch after branch-level timers identify a repeated hot shape with a simple path.",
        },
        {
            "candidate": "Model-structure conv reduction",
            "can_optimize_conv": "yes_by_avoiding_work",
            "fit": "high",
            "evidence": "Conv is >50% E2E; reducing high-resolution channel/blocks can save compute independent of backend ceiling.",
            "risk": "Accuracy recovery required; must run COCO gate.",
            "next_experiment": "Use direction-3 training branch to reduce high-resolution C2f/neck conv while preserving DFL-aware head.",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["candidate", "can_optimize_conv", "fit", "evidence", "risk", "next_experiment"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(
    path: Path,
    operator: dict[str, Any],
    source_rows: list[dict[str, str]],
    conv_options: dict[str, Any],
    layout_copy: dict[str, Any],
    libs: list[dict[str, Any]],
    top_rows: list[dict[str, Any]],
) -> None:
    selected_total = fnum(operator.get("selected_total_ms"))
    priority_rows = operator.get("priority_rows", [])
    conv_priority = next((row for row in priority_rows if row.get("target") == "Convolution kernels"), {})
    layout_priority = next((row for row in priority_rows if "layout" in row.get("target", "").lower()), {})
    conv_ms = fnum(conv_priority.get("measured_ms"))
    conv_share = fnum(conv_priority.get("total_share"))
    layout_decision = layout_copy.get("decision", "-")
    native = conv_options.get("baseline", {})
    best = conv_options.get("best", {})
    native_ms = fnum(native.get("mean_ms"))
    best_ms = fnum(best.get("mean_ms"))
    best_speedup = native_ms / best_ms if native_ms and best_ms else 0.0

    lines = [
        "# Convolution Kernel Optimization Audit",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Executive Conclusion",
        "",
        f"- Current selected route E2E: `{selected_total:.4f}` ms/frame.",
        f"- Convolution kernels are the largest hotspot: `{conv_ms:.4f}` ms/frame, `{conv_share * 100:.2f}%` of E2E.",
        f"- Layout copy microbench decision: `{layout_decision}`; manual NEON copy is local/mixed, not the main optimization route.",
        f"- NCNN native default is still the best convolution option in the corrected option matrix: `{native_ms:.4f}` ms; best observed mode=`{best.get('mode')}`, speedup=`{best_speedup:.4f}x`.",
        "- Therefore the next valid convolution work is branch-level profiling and shape-specific proof, not generic compiler flags or claiming AOR as a conv accelerator.",
        "",
        "## Hot Conv Shapes",
        "",
        "| Rank | Tag | Shape | Elempack | Calls | Total ms | Mean ms |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for i, row in enumerate(top_rows, 1):
        lines.append(
            f"| {i} | `{row.get('tag')}` | {row.get('shape')} | {row.get('elempack')} | {row.get('calls')} | {row.get('total_ms'):.4f} | {row.get('mean_ms'):.6f} |"
        )

    lines.extend(
        [
            "",
            "## Acceleration Library Fit For Conv",
            "",
            "| Candidate | Can optimize conv? | Fit | Evidence | Next experiment |",
            "|---|---|---|---|---|",
        ]
    )
    for row in libs:
        lines.append(
            f"| {row['candidate']} | `{row['can_optimize_conv']}` | {row['fit']} | {row['evidence']} | {row['next_experiment']} |"
        )

    lines.extend(
        [
            "",
            "## Decision Tree",
            "",
            "1. Add branch-level timers inside `Convolution_arm::forward` to split Winograd / SGEMM / Direct / FP16 / BF16 paths per hot shape.",
            "2. If one branch dominates and has simple shape repetition, attempt a source-level NCNN patch or shape-specific microkernel.",
            "3. If NCNN branch is already near optimal, test ACL only as top-shape microbench, not full backend replacement.",
            "4. If ACL/OpenBLAS do not beat NCNN without layout overhead, move innovation to model-structure compute reduction.",
            "5. Any candidate must pass tensor consistency, COCO subset gate, and Phytium tensor/video E2E gate.",
            "",
            "## Source Notes",
            "",
        ]
    )
    for item in SOURCES:
        lines.append(f"- [{item['name']}]({item['url']}): {item['evidence']}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- Operator priority: `results/json/operator_time_priority.json`",
            "- Layout copy microbench: `docs/report/layout_copy_microbench.md`",
            "- Conv option matrix: `docs/report/ncnn_conv_option_matrix.md`",
            "- Library-fit CSV: `results/raw_csv/convolution_kernel_library_fit.csv`",
            "- Audit JSON: `results/json/convolution_kernel_optimization_audit.json`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-json", default="results/json/operator_time_priority.json")
    parser.add_argument("--source-csv", default="results/raw_csv/ncnn_source_timers_yolo11n_640.csv")
    parser.add_argument("--conv-option-json", default="results/json/ncnn_conv_option_matrix.json")
    parser.add_argument("--layout-copy-json", default="results/json/layout_copy_microbench.json")
    parser.add_argument("--json", default="results/json/convolution_kernel_optimization_audit.json")
    parser.add_argument("--csv", default="results/raw_csv/convolution_kernel_library_fit.csv")
    parser.add_argument("--md", default="docs/report/convolution_kernel_optimization_audit.md")
    args = parser.parse_args()

    operator = load_json(Path(args.operator_json))
    source_rows = load_csv(Path(args.source_csv))
    conv_options = load_json(Path(args.conv_option_json))
    layout_copy = load_json(Path(args.layout_copy_json))
    libs = library_rows(conv_options)
    hot_rows = top_conv_rows(source_rows)
    out = {
        "timestamp": time.strftime("%F %T"),
        "operator_json": args.operator_json,
        "source_csv": args.source_csv,
        "conv_option_json": args.conv_option_json,
        "layout_copy_json": args.layout_copy_json,
        "sources": SOURCES,
        "hot_conv_rows": hot_rows,
        "library_fit": libs,
        "next_decision": {
            "primary": "branch_level_ncnn_convolution_profiling",
            "secondary": "acl_top_shape_microbench_only_if_branch_profile_shows_external_kernel_opportunity",
            "reject": "aor_as_convolution_accelerator",
        },
        "artifact_paths": {"json": args.json, "csv": args.csv, "md": args.md},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), libs)
    write_md(Path(args.md), operator, source_rows, conv_options, layout_copy, libs, hot_rows)
    print(f"convolution audit json: {args.json}")
    print(f"convolution audit csv: {args.csv}")
    print(f"convolution audit md: {args.md}")


if __name__ == "__main__":
    main()

