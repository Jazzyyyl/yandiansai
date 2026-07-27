from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run profiled NCNN source timers and summarize raw timer JSON")
    parser.add_argument("--bench", default="build/ncnn_runner_profiled/ncnn_infer_bench")
    parser.add_argument("--param", required=True)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--input-bin", required=True)
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--raw-json", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    return parser.parse_args()


def tag_group(tag: str) -> str:
    if "convert_packing" in tag:
        return "convert_packing"
    if "Concat" in tag:
        return "concat"
    if "Slice" in tag:
        return "slice"
    if "Split" in tag:
        return "split"
    if "Swish" in tag:
        return "swish"
    if "ConvolutionDepthWise" in tag:
        return "depthwise_conv"
    if "Convolution" in tag:
        return "conv"
    return "other"


def run_profile(args: argparse.Namespace) -> Dict[str, Any]:
    raw_path = Path(args.raw_json)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raw_path.unlink()
    command = [
        args.bench,
        "--param",
        args.param,
        "--bin",
        args.bin,
        "--input-size",
        str(args.input_size),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--input-bin",
        args.input_bin,
    ]
    env = dict(__import__("os").environ)
    env["NCNN_PHYT_PROFILE_OUT"] = str(raw_path)
    env["NCNN_PHYT_PROFILE_LABEL"] = args.label
    started = time.time()
    raw_stdout = subprocess.check_output(command, text=True, env=env)
    elapsed = time.time() - started
    bench = json.loads(raw_stdout)
    if not raw_path.exists():
        raise RuntimeError(f"profile raw json was not created: {raw_path}")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = raw.get("rows", [])
    for row in rows:
        row["group"] = tag_group(str(row.get("tag", "")))
        row["total_ms"] = float(row.get("total_us", 0.0) or 0.0) / 1000.0
        row["mean_ms"] = float(row.get("mean_us", 0.0) or 0.0) / 1000.0
        row["max_ms"] = float(row.get("max_us", 0.0) or 0.0) / 1000.0
        row["shape"] = f"{row.get('w')}x{row.get('h')}x{row.get('c')}"
    return {
        "timestamp": time.strftime("%F %T"),
        "label": args.label,
        "command": " ".join(command),
        "elapsed_seconds": elapsed,
        "bench": bench,
        "raw_json": str(raw_path),
        "rows": rows,
    }


def summarize_groups(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    totals: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        group = row["group"]
        dst = totals.setdefault(group, {"group": group, "calls": 0, "total_ms": 0.0, "max_ms": 0.0, "shapes": 0})
        dst["calls"] += int(row.get("calls", 0) or 0)
        dst["total_ms"] += float(row.get("total_ms", 0.0) or 0.0)
        dst["max_ms"] = max(float(dst["max_ms"]), float(row.get("max_ms", 0.0) or 0.0))
        dst["shapes"] += 1
    total = sum(float(v["total_ms"]) for v in totals.values())
    out = []
    for item in totals.values():
        item["share"] = float(item["total_ms"]) / total if total > 0 else 0.0
        out.append(item)
    return sorted(out, key=lambda r: float(r["total_ms"]), reverse=True)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "group",
        "tag",
        "shape",
        "dims",
        "w",
        "h",
        "c",
        "elempack",
        "target_elempack",
        "input_count",
        "calls",
        "total_us",
        "mean_us",
        "max_us",
        "total_ms",
        "mean_ms",
        "max_ms",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda r: float(r.get("total_ms", 0.0) or 0.0), reverse=True):
            writer.writerow(row)


def write_md(path: Path, report: Dict[str, Any], groups: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    rows = sorted(report["rows"], key=lambda r: float(r.get("total_ms", 0.0) or 0.0), reverse=True)
    bench = report["bench"]
    lines = [
        f"# NCNN Source Timer Profile: {args.label}",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Run Configuration",
        "",
        f"- Bench: `{args.bench}`",
        f"- Param: `{args.param}`",
        f"- Input tensors: `{args.input_bin}`",
        f"- Input size: `{args.input_size}`",
        f"- Threads / packing: `{args.threads}` / `{args.packing}`",
        f"- Runs / warmup: `{args.runs}` / `{args.warmup}`",
        f"- Bench mean: {float(bench.get('mean_ms', 0.0)):.4f} ms/frame",
        f"- Profile raw JSON: `{args.raw_json}`",
        "",
        "## Group Totals",
        "",
        "| Group | Calls | Shapes | Total ms | Share | Max single call ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in groups:
        lines.append(
            f"| {row['group']} | {row['calls']} | {row['shapes']} | {row['total_ms']:.4f} | "
            f"{row['share'] * 100:.2f}% | {row['max_ms']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Top Timer Rows",
            "",
            "| Rank | Group | Tag | Shape | Elempack | Target pack | Calls | Total ms | Mean us | Max us |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(rows[:25], 1):
        lines.append(
            f"| {idx} | {row.get('group')} | `{row.get('tag')}` | {row.get('shape')} | "
            f"{row.get('elempack')} | {row.get('target_elempack')} | {row.get('calls')} | "
            f"{float(row.get('total_ms', 0.0)):.4f} | {float(row.get('mean_us', 0.0)):.2f} | "
            f"{float(row.get('max_us', 0.0)):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Summary JSON: `{args.summary_json}`",
            f"- CSV: `{args.csv}`",
            f"- Raw JSON: `{args.raw_json}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run_profile(args)
    groups = summarize_groups(report["rows"])
    report["groups"] = groups
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["rows"])
    write_md(Path(args.md), report, groups, args)
    print(f"source timer summary json: {args.summary_json}")
    print(f"source timer csv: {args.csv}")
    print(f"source timer md: {args.md}")


if __name__ == "__main__":
    main()

