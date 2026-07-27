#!/usr/bin/env python3
"""Summarize exact NCNN convolution branch metadata profile."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


PREFIX = "Convolution_arm::branch_"


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def parse_tag(tag: str) -> tuple[str, dict[str, str]]:
    parts = tag.split("|")
    base = parts[0]
    branch = base[len(PREFIX) :] if base.startswith(PREFIX) else base
    meta: dict[str, str] = {}
    for part in parts[1:]:
        if "=" in part:
            key, value = part.split("=", 1)
            meta[key] = value
    return branch, meta


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def exact_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        tag = str(row.get("tag", ""))
        if not tag.startswith(PREFIX):
            continue
        branch, meta = parse_tag(tag)
        if not meta:
            continue
        item = dict(row)
        item["branch"] = branch
        item["shape"] = f"{row.get('w')}x{row.get('h')}x{row.get('c')}"
        item["logical_in_from_blob"] = int(fnum(row.get("c"))) * int(fnum(row.get("elempack"), 1.0))
        for key in ["kw", "kh", "sw", "sh", "dw", "dh", "in", "out", "act"]:
            item[key] = int(fnum(meta.get(key), -1.0))
        item["exact_key"] = (
            f"{branch}:shape={item['shape']}:pack={item.get('elempack')}:"
            f"k={item['kw']}x{item['kh']}:s={item['sw']}x{item['sh']}:"
            f"d={item['dw']}x{item['dh']}:in={item['in']}:out={item['out']}:act={item['act']}"
        )
        out.append(item)
    return out


def summarize(rows: list[dict[str, Any]], key: str, total: float) -> list[dict[str, Any]]:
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
                "branches": set(),
                "shapes": set(),
            },
        )
        dst["calls"] += int(fnum(row.get("calls")))
        dst["total_ms"] += fnum(row.get("total_ms"))
        dst["max_ms"] = max(fnum(dst.get("max_ms")), fnum(row.get("max_ms")))
        dst["branches"].add(str(row.get("branch")))
        dst["shapes"].add(str(row.get("shape")))
    out: list[dict[str, Any]] = []
    for item in groups.values():
        item["share"] = fnum(item.get("total_ms")) / total if total else 0.0
        item["branch_count"] = len(item.pop("branches"))
        item["shape_count"] = len(item.pop("shapes"))
        item["mean_ms"] = fnum(item.get("total_ms")) / max(1, int(item.get("calls", 0)))
        out.append(item)
    return sorted(out, key=lambda row: fnum(row.get("total_ms")), reverse=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "exact_key",
        "branch",
        "shape",
        "w",
        "h",
        "c",
        "elempack",
        "logical_in_from_blob",
        "kw",
        "kh",
        "sw",
        "sh",
        "dw",
        "dh",
        "in",
        "out",
        "act",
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
    fields = [key, "calls", "total_ms", "mean_ms", "max_ms", "share", "branch_count", "shape_count"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]], by_exact: list[dict[str, Any]], by_branch: list[dict[str, Any]], coverage: dict[str, float], args: argparse.Namespace) -> None:
    bench = summary.get("bench", {})
    lines = [
        "# NCNN Convolution Exact Shape Profile",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Run",
        "",
        f"- Source summary: `{args.summary_json}`",
        f"- Bench mean: `{fnum(bench.get('mean_ms')):.4f}` ms/frame",
        f"- Exact rows: `{len(rows)}`",
        f"- Exact branch total: `{coverage['exact_ms']:.4f}` ms",
        f"- Conv forward total: `{coverage['conv_forward_ms']:.4f}` ms",
        f"- Exact / conv coverage: `{coverage['exact_over_conv'] * 100:.2f}%`",
        "",
        "## Branch Summary",
        "",
        "| Branch | Calls | Total ms | Share | Shapes | Mean ms | Max ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_branch:
        lines.append(
            f"| `{row.get('branch')}` | {row.get('calls')} | {fnum(row.get('total_ms')):.4f} | "
            f"{fnum(row.get('share')) * 100:.2f}% | {row.get('shape_count')} | {fnum(row.get('mean_ms')):.6f} | {fnum(row.get('max_ms')):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Top Exact Shapes",
            "",
            "| Rank | Branch | Shape | k/s/d | in->out | act | Calls | Total ms | Share | Mean ms |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(rows[:24], 1):
        lines.append(
            f"| {idx} | `{row.get('branch')}` | `{row.get('shape')}`, pack{row.get('elempack')} | "
            f"{row.get('kw')}x{row.get('kh')}/s{row.get('sw')}x{row.get('sh')}/d{row.get('dw')}x{row.get('dh')} | "
            f"{row.get('in')}->{row.get('out')} | {row.get('act')} | {row.get('calls')} | "
            f"{fnum(row.get('total_ms')):.4f} | {fnum(row.get('total_ms')) / coverage['exact_ms'] * 100 if coverage['exact_ms'] else 0.0:.2f}% | "
            f"{fnum(row.get('mean_ms')):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Next Use",
            "",
            "- `kw=1,kh=1` 且 `fp16sa_sgemm` 占比高：优先看 NCNN 1x1/im2col/GEMM 是否有可跳过 layout 或更优线程切分。",
            "- `kw=3,kh=3,s=1` 且 `fp16sa_winograd63` 占比高：只对 top layer 研究 Winograd transform/GEMM/output fusion。",
            "- `kw=3,kh=3,s=2` direct 占比高：与预处理输入布局融合或模型下采样结构优化联动。",
            "- 若 exact top layer 分散，源码级卷积内核不适合作为主创新，应回到模型结构减算。",
            "",
            "## Artifacts",
            "",
            f"- Exact JSON: `{args.out_json}`",
            f"- Exact rows CSV: `{args.csv}`",
            f"- Exact summary CSV: `{args.exact_csv}`",
            f"- Branch summary CSV: `{args.branch_csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", default="results/json/ncnn_conv_exact_profile_yolo11n_640.json")
    parser.add_argument("--out-json", default="results/json/ncnn_conv_exact_shape_profile.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_conv_exact_shape_profile_rows.csv")
    parser.add_argument("--exact-csv", default="results/raw_csv/ncnn_conv_exact_shape_profile.csv")
    parser.add_argument("--branch-csv", default="results/raw_csv/ncnn_conv_exact_shape_profile_by_branch.csv")
    parser.add_argument("--md", default="docs/report/ncnn_conv_exact_shape_profile.md")
    args = parser.parse_args()

    summary = load_summary(Path(args.summary_json))
    rows = exact_rows(summary.get("rows", []))
    exact_total = sum(fnum(row.get("total_ms")) for row in rows)
    conv_forward_total = sum(fnum(row.get("total_ms")) for row in summary.get("rows", []) if row.get("tag") == "Convolution_arm::forward")
    by_exact = summarize(rows, "exact_key", exact_total)
    by_branch = summarize(rows, "branch", exact_total)
    coverage = {
        "exact_ms": exact_total,
        "conv_forward_ms": conv_forward_total,
        "exact_over_conv": exact_total / conv_forward_total if conv_forward_total else 0.0,
    }
    out = {
        "timestamp": time.strftime("%F %T"),
        "summary_json": args.summary_json,
        "coverage": coverage,
        "by_exact": by_exact,
        "by_branch": by_branch,
        "rows": rows,
        "artifact_paths": {
            "json": args.out_json,
            "csv": args.csv,
            "exact_csv": args.exact_csv,
            "branch_csv": args.branch_csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_summary_csv(Path(args.exact_csv), by_exact, "exact_key")
    write_summary_csv(Path(args.branch_csv), by_branch, "branch")
    write_md(Path(args.md), summary, sorted(rows, key=lambda r: fnum(r.get("total_ms")), reverse=True), by_exact, by_branch, coverage, args)
    print(f"exact conv profile json: {args.out_json}")
    print(f"exact conv profile md: {args.md}")


if __name__ == "__main__":
    main()

