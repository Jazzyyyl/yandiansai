#!/usr/bin/env python3
"""Benchmark NCNN convolution algorithm/runtime options on Phytium."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--input-bin", default="results/ablation/ncnn_video_input_tensors.bin")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--include-precision-storage", action="store_true")
    parser.add_argument("--json", default="results/json/ncnn_conv_option_matrix.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_conv_option_matrix.csv")
    parser.add_argument("--md", default="docs/report/ncnn_conv_option_matrix.md")
    return parser.parse_args()


def bool_int(value: bool) -> str:
    return "1" if value else "0"


def run_one(args: argparse.Namespace, row: dict[str, Any]) -> dict[str, Any]:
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
        "--winograd",
        str(row["winograd"]),
        "--sgemm",
        str(row["sgemm"]),
        "--bf16-storage",
        str(row["bf16_storage"]),
        "--fp16-storage",
        str(row["fp16_storage"]),
        "--fp16-arithmetic",
        str(row["fp16_arithmetic"]),
    ]
    if args.input_bin:
        command.extend(["--input-bin", args.input_bin])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data["mode"] = row.get("mode", "")
    data["command"] = " ".join(command)
    return data


def candidate_rows(include_precision_storage: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "mode": "native_default",
            "winograd": -1,
            "sgemm": -1,
            "bf16_storage": -1,
            "fp16_storage": -1,
            "fp16_arithmetic": -1,
        }
    ]
    for winograd, sgemm in itertools.product([1, 0], [1, 0]):
        rows.append(
            {
                "mode": f"explicit_fp32_w{winograd}_s{sgemm}",
                "winograd": winograd,
                "sgemm": sgemm,
                "bf16_storage": 0,
                "fp16_storage": 0,
                "fp16_arithmetic": 0,
            }
        )
    if include_precision_storage:
        for bf16, fp16_storage, fp16_arithmetic in [(1, 0, 0), (0, 1, 0), (0, 1, 1)]:
            rows.append(
                {
                    "mode": f"storage_bf16{bf16}_fp16{fp16_storage}_arith{fp16_arithmetic}",
                    "winograd": 1,
                    "sgemm": 1,
                    "bf16_storage": bf16,
                    "fp16_storage": fp16_storage,
                    "fp16_arithmetic": fp16_arithmetic,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], baseline_ms: float) -> None:
    fields = [
        "mode",
        "winograd",
        "sgemm",
        "bf16_storage",
        "fp16_storage",
        "fp16_arithmetic",
        "threads",
        "packing",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "fps_mean",
        "speedup_vs_default",
        "input_samples",
        "command",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            mean_ms = float(out.get("mean_ms") or 0.0)
            out["speedup_vs_default"] = baseline_ms / mean_ms if baseline_ms and mean_ms else 0.0
            writer.writerow(out)


def write_md(path: Path, rows: list[dict[str, Any]], args: argparse.Namespace, baseline: dict[str, Any], best: dict[str, Any]) -> None:
    baseline_ms = float(baseline.get("mean_ms") or 0.0)
    best_ms = float(best.get("mean_ms") or 0.0)
    best_speedup = baseline_ms / best_ms if baseline_ms and best_ms else 0.0
    decision = "keep_default_ncnn_conv_path"
    if best and best is not baseline and best_speedup >= 1.03:
        decision = "promote_option_candidate_needs_accuracy_gate"
    elif best and best is not baseline and best_speedup >= 1.01:
        decision = "hold_tiny_gain_needs_repeat"

    lines = [
        "# NCNN Convolution Option Matrix",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Purpose",
        "",
        "This benchmark checks whether the largest hotspot, `Convolution_arm::forward`, can be improved by NCNN's built-in convolution algorithm/storage switches before attempting external-library replacement.",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
        f"| model | `{args.param}` |",
        f"| input_bin | `{args.input_bin}` |",
        f"| input_size | {args.input_size} |",
        f"| threads | {args.threads} |",
        f"| packing | {args.packing} |",
        f"| warmup/runs | {args.warmup}/{args.runs} |",
        "",
        "## Results",
        "",
        "| Mode | Winograd | SGEMM | BF16 storage | FP16 storage | FP16 arithmetic | Mean ms | p50 | p95 | Speedup vs native default |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: float(r.get("mean_ms") or 1e99)):
        mean_ms = float(row.get("mean_ms") or 0.0)
        speedup = baseline_ms / mean_ms if baseline_ms and mean_ms else 0.0
        lines.append(
            f"| `{row.get('mode')}` | {row.get('winograd')} | {row.get('sgemm')} | "
            f"{row.get('bf16_storage')} | {row.get('fp16_storage')} | "
            f"{row.get('fp16_arithmetic')} | {mean_ms:.4f} | "
            f"{float(row.get('p50_ms') or 0.0):.4f} | {float(row.get('p95_ms') or 0.0):.4f} | {speedup:.4f}x |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{decision}`",
            f"- Native NCNN default path: mean={baseline_ms:.4f} ms.",
            f"- Best observed path: mode=`{best.get('mode')}`, winograd={best.get('winograd')}, sgemm={best.get('sgemm')}, bf16={best.get('bf16_storage')}, fp16={best.get('fp16_storage')}, fp16_arithmetic={best.get('fp16_arithmetic')}, mean={best_ms:.4f} ms, speedup={best_speedup:.4f}x.",
            "- If a non-default path wins by >= 3%, it must next pass tensor consistency and COCO subset gates before entering the mainline.",
            "- If default wins or the gain is < 1%, convolution optimization should move to source-level kernel profiling or model-structure compute reduction, not simple option flipping.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for candidate in candidate_rows(args.include_precision_storage):
        rows.append(run_one(args, candidate))
    baseline = next(row for row in rows if row.get("mode") == "native_default")
    best = min(rows, key=lambda row: float(row.get("mean_ms") or 1e99))
    report = {
        "timestamp": time.strftime("%F %T"),
        "rows": rows,
        "baseline": baseline,
        "best": best,
        "artifact_paths": {"json": args.json, "csv": args.csv, "md": args.md},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows, float(baseline.get("mean_ms") or 0.0))
    write_md(Path(args.md), rows, args, baseline, best)
    print(f"conv option matrix json: {args.json}")
    print(f"conv option matrix csv: {args.csv}")
    print(f"conv option matrix md: {args.md}")


if __name__ == "__main__":
    main()

