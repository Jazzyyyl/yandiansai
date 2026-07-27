from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_PROFILES = [
    {
        "name": "yolo11n_640",
        "param": "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param",
        "bin": "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin",
        "input_bin": "results/ablation/ncnn_video_input_tensors.bin",
        "meta_json": "results/json/ncnn_video_input_tensors.json",
        "input_size": 640,
    },
    {
        "name": "yolo11n_576",
        "param": "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param",
        "bin": "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.bin",
        "input_bin": "results/ablation/ncnn_video_input_tensors_img576.bin",
        "meta_json": "results/json/ncnn_video_input_tensors_img576.json",
        "input_size": 576,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run R3 tail decode consistency and fast-path benchmark matrix")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_tail_decode_fast")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--compare-limit", type=int, default=20)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--json", default="results/json/r3_tail_decode_fast_benchmark.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_tail_decode_fast_benchmark.csv")
    parser.add_argument("--md", default="docs/report/r3_tail_decode_fast_benchmark.md")
    return parser.parse_args()


def parse_json_stdout(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"runner did not emit JSON: {stdout[:500]}")
    return json.loads(stdout[start : end + 1])


def nested(data: Dict[str, Any], *keys: str, default: Any = 0.0) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def validate_profile(profile: Dict[str, Any]) -> List[str]:
    missing: List[str] = []
    for key in ["param", "bin", "input_bin", "meta_json"]:
        if not Path(str(profile[key])).exists():
            missing.append(str(profile[key]))
    return missing


def run_profile(args: argparse.Namespace, profile: Dict[str, Any]) -> Dict[str, Any]:
    cmd = [
        args.runner,
        "--param",
        profile["param"],
        "--bin",
        profile["bin"],
        "--input-bin",
        profile["input_bin"],
        "--meta-json",
        profile["meta_json"],
        "--input-size",
        str(profile["input_size"]),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--runs",
        str(args.runs),
        "--warmup",
        str(args.warmup),
        "--compare-limit",
        str(args.compare_limit),
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True, check=True)
    row = parse_json_stdout(completed.stdout)
    row["profile"] = profile["name"]
    row["command"] = " ".join(cmd)
    return row


def flatten(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "profile": row.get("profile"),
        "input_size": row.get("input_size"),
        "input_samples": row.get("input_samples"),
        "threads": row.get("threads"),
        "packing": row.get("packing"),
        "runs": row.get("runs"),
        "warmup": row.get("warmup"),
        "selected_dfl_layout": row.get("selected_dfl_layout"),
        "baseline_total_mean_ms": nested(row, "timing", "baseline_total", "mean_ms"),
        "baseline_extract_mean_ms": nested(row, "timing", "baseline_extract", "mean_ms"),
        "baseline_decode_mean_ms": nested(row, "timing", "baseline_decode", "mean_ms"),
        "fast_total_mean_ms": nested(row, "timing", "fast_total", "mean_ms"),
        "fast_extract_mean_ms": nested(row, "timing", "fast_extract", "mean_ms"),
        "fast_decode_mean_ms": nested(row, "timing", "fast_decode", "mean_ms"),
        "speedup_vs_baseline_total": row.get("speedup_vs_baseline_total", 0.0),
        "compare_samples": nested(row, "compare", "samples"),
        "max_abs": nested(row, "compare", "max_abs"),
        "mean_abs": nested(row, "compare", "mean_abs"),
        "cosine": nested(row, "compare", "cosine"),
        "mean_keep_iou": nested(row, "compare", "mean_keep_iou"),
        "mean_candidate_delta": nested(row, "compare", "mean_candidate_delta"),
        "mean_keep_delta": nested(row, "compare", "mean_keep_delta"),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    flat = [flatten(row) for row in rows]
    fields = list(flat[0].keys()) if flat else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    skipped = report["skipped"]
    lines = [
        "# R3 Tail Decode Fast Benchmark",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Matrix",
        "",
        "| Profile | Layout | Baseline ms | Fast ms | Speedup | Mean Abs | Max Abs | Cosine | Keep IoU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        f = flatten(row)
        lines.append(
            f"| {f['profile']} | {f['selected_dfl_layout']} | {float(f['baseline_total_mean_ms']):.4f} | "
            f"{float(f['fast_total_mean_ms']):.4f} | {float(f['speedup_vs_baseline_total']):.4f}x | "
            f"{float(f['mean_abs']):.6f} | {float(f['max_abs']):.6f} | {float(f['cosine']):.8f} | "
            f"{float(f['mean_keep_iou']):.6f} |"
        )
    if skipped:
        lines.extend(["", "## Skipped", "", "| Profile | Missing |", "|---|---|"])
        for item in skipped:
            lines.append(f"| {item['profile']} | `{'; '.join(item['missing'])}` |")
    lines.extend(
        [
            "",
            "## Decision Gate",
            "",
            "- Consistency target: cosine close to 1.0, low box/detection drift, and no systematic keep-count drift.",
            "- Speed target: fast path should improve total tensor E2E by at least 5% before entering COCO accuracy gate.",
            "- If consistency passes but speed fails, the next step is higher-upside `267/282/297 -> decode`, not `301 -> decode`.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for profile in DEFAULT_PROFILES:
        missing = validate_profile(profile)
        if missing:
            if args.allow_missing:
                skipped.append({"profile": profile["name"], "missing": missing})
                continue
            raise SystemExit(f"profile {profile['name']} missing files: {missing}")
        rows.append(run_profile(args, profile))
    report = {
        "timestamp": time.strftime("%F %T"),
        "runner": args.runner,
        "rows": rows,
        "skipped": skipped,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"tail decode matrix json: {args.json}")
    print(f"tail decode matrix csv: {args.csv}")
    print(f"tail decode matrix md: {args.md}")
    print(f"rows: {len(rows)} skipped: {len(skipped)}")


if __name__ == "__main__":
    main()

