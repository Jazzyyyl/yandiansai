#!/usr/bin/env python3
"""Summarize NCNN convolution branch-level profile rows."""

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


def branch_name(tag: str) -> str:
    prefix = "Convolution_arm::branch_"
    if tag.startswith(prefix):
        return tag[len(prefix) :]
    return tag


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def branch_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        tag = str(row.get("tag", ""))
        if not tag.startswith("Convolution_arm::branch_"):
            continue
        enriched = dict(row)
        enriched["branch"] = branch_name(tag)
        enriched["shape"] = f"{row.get('w')}x{row.get('h')}x{row.get('c')}"
        out.append(enriched)
    return out


def algorithm_branch_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outer = {"fp16sa", "fp16s", "bf16s"}
    inner = [row for row in rows if row.get("branch") not in outer]
    return inner or rows


def total_for(rows: list[dict[str, Any]], tag: str) -> float:
    return sum(fnum(row.get("total_ms")) for row in rows if row.get("tag") == tag)


def summarize_by(rows: list[dict[str, Any]], key: str, total: float) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = str(row.get(key, ""))
        dst = groups.setdefault(
            name,
            {
                key: name,
                "calls": 0,
                "total_ms": 0.0,
                "max_ms": 0.0,
                "shapes": set(),
                "elempacks": set(),
            },
        )
        dst["calls"] += int(fnum(row.get("calls")))
        dst["total_ms"] += fnum(row.get("total_ms"))
        dst["max_ms"] = max(fnum(dst.get("max_ms")), fnum(row.get("max_ms")))
        dst["shapes"].add(str(row.get("shape")))
        dst["elempacks"].add(str(row.get("elempack")))
    out = []
    for item in groups.values():
        item["shape_count"] = len(item.pop("shapes"))
        item["elempacks"] = ",".join(sorted(item["elempacks"]))
        item["share_of_branch"] = fnum(item.get("total_ms")) / total if total else 0.0
        out.append(item)
    return sorted(out, key=lambda row: fnum(row.get("total_ms")), reverse=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "branch",
        "tag",
        "shape",
        "dims",
        "w",
        "h",
        "c",
        "elempack",
        "calls",
        "total_ms",
        "mean_ms",
        "max_ms",
        "total_us",
        "mean_us",
        "max_us",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda r: fnum(r.get("total_ms")), reverse=True):
            writer.writerow(row)


def write_summary_csv(path: Path, rows: list[dict[str, Any]], key: str) -> None:
    fields = [key, "calls", "total_ms", "max_ms", "shape_count", "elempacks", "share_of_branch"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: dict[str, Any], branches: list[dict[str, Any]], by_branch: list[dict[str, Any]], by_shape: list[dict[str, Any]], coverage: dict[str, float], args: argparse.Namespace) -> None:
    bench = report.get("bench", {})
    lines = [
        "# NCNN Convolution Branch Profile",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Run",
        "",
        f"- Source summary: `{args.summary_json}`",
        f"- Bench mean: `{fnum(bench.get('mean_ms')):.4f}` ms/frame",
        f"- Branch rows: `{len(branches)}`",
        f"- Conv forward total: `{coverage.get('conv_forward_ms', 0.0):.4f}` ms in profiled run",
        f"- Branch total: `{coverage.get('branch_ms', 0.0):.4f}` ms",
        f"- Branch / conv coverage: `{coverage.get('branch_over_conv', 0.0) * 100:.2f}%`",
        "",
        "## Branch Totals",
        "",
        "| Branch | Calls | Total ms | Share of branch | Shapes | Elempacks | Max ms |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in by_branch:
        lines.append(
            f"| `{row.get('branch')}` | {row.get('calls')} | {fnum(row.get('total_ms')):.4f} | "
            f"{fnum(row.get('share_of_branch')) * 100:.2f}% | {row.get('shape_count')} | "
            f"{row.get('elempacks')} | {fnum(row.get('max_ms')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Top Branch Shapes",
            "",
            "| Rank | Branch+Shape | Calls | Total ms | Share of branch | Elempacks | Max ms |",
            "|---:|---|---:|---:|---:|---|---:|",
        ]
    )
    for idx, row in enumerate(by_shape[:20], 1):
        lines.append(
            f"| {idx} | `{row.get('branch_shape')}` | {row.get('calls')} | {fnum(row.get('total_ms')):.4f} | "
            f"{fnum(row.get('share_of_branch')) * 100:.2f}% | {row.get('elempacks')} | {fnum(row.get('max_ms')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If `sgemm` dominates, external GEMM or ACL tests are only meaningful for the matching hot shapes and must include layout/im2col overhead.",
            "- If Winograd dominates, prioritize NCNN tile/threshold experiments instead of OpenBLAS.",
            "- If direct packed high-resolution shapes dominate, consider Conv+SiLU epilogue fusion or model-structure compute reduction before writing a full convolution kernel.",
            "",
            "## Artifacts",
            "",
            f"- Branch JSON: `{args.out_json}`",
            f"- Branch rows CSV: `{args.csv}`",
            f"- Branch summary CSV: `{args.branch_csv}`",
            f"- Shape summary CSV: `{args.shape_csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", default="results/json/ncnn_conv_branch_profile_yolo11n_640.json")
    parser.add_argument("--out-json", default="results/json/ncnn_conv_branch_profile_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_conv_branch_profile_rows.csv")
    parser.add_argument("--branch-csv", default="results/raw_csv/ncnn_conv_branch_profile_by_branch.csv")
    parser.add_argument("--shape-csv", default="results/raw_csv/ncnn_conv_branch_profile_by_shape.csv")
    parser.add_argument("--md", default="docs/report/ncnn_conv_branch_profile.md")
    args = parser.parse_args()

    report = load_report(Path(args.summary_json))
    rows = report.get("rows", [])
    branches_all = branch_rows(rows)
    branches = algorithm_branch_rows(branches_all)
    branch_total = sum(fnum(row.get("total_ms")) for row in branches)
    conv_forward_total = total_for(rows, "Convolution_arm::forward")
    by_branch = summarize_by(branches, "branch", branch_total)

    for row in branches:
        row["branch_shape"] = f"{row.get('branch')}:{row.get('shape')}"
    by_shape = summarize_by(branches, "branch_shape", branch_total)

    coverage = {
        "branch_ms": branch_total,
        "conv_forward_ms": conv_forward_total,
        "branch_over_conv": branch_total / conv_forward_total if conv_forward_total else 0.0,
    }
    out = {
        "timestamp": time.strftime("%F %T"),
        "summary_json": args.summary_json,
        "coverage": coverage,
        "branch_rows_all_count": len(branches_all),
        "by_branch": by_branch,
        "by_shape": by_shape,
        "branch_rows": branches,
        "artifact_paths": {
            "json": args.out_json,
            "csv": args.csv,
            "branch_csv": args.branch_csv,
            "shape_csv": args.shape_csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), branches)
    write_summary_csv(Path(args.branch_csv), by_branch, "branch")
    write_summary_csv(Path(args.shape_csv), by_shape, "branch_shape")
    write_md(Path(args.md), report, branches, by_branch, by_shape, coverage, args)
    print(f"conv branch profile json: {args.out_json}")
    print(f"conv branch profile md: {args.md}")


if __name__ == "__main__":
    main()

