from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark each successful NCNN runner build matrix row")
    parser.add_argument("--matrix-csv", default="results/raw_csv/ncnn_phytium_build_matrix.csv")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--input-bin", default="results/ablation/ncnn_video_input_tensors.bin")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", default="results/json/ncnn_phytium_build_benchmark.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_phytium_build_benchmark.csv")
    parser.add_argument("--md", default="docs/report/ncnn_phytium_build_benchmark.md")
    return parser.parse_args()


def load_matrix(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_bench(row: Dict[str, str], args: argparse.Namespace) -> Dict[str, Any]:
    bench = str(Path(row["build_dir"]) / "ncnn_infer_bench")
    command = [
        bench,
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
    ]
    if args.input_bin:
        command.extend(["--input-bin", args.input_bin])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data.update(
        {
            "compiler": row.get("compiler", ""),
            "fast_math": row.get("fast_math", ""),
            "lto": row.get("lto", ""),
            "build_dir": row.get("build_dir", ""),
            "bench": bench,
            "command": " ".join(command),
        }
    )
    return data


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "compiler",
        "fast_math",
        "lto",
        "build_dir",
        "threads",
        "packing",
        "warmup",
        "runs",
        "input_size",
        "input_bin",
        "input_samples",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "fps_mean",
        "output_shape",
        "bench",
        "command",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["output_shape"] = json.dumps(out.get("output_shape", []), ensure_ascii=False)
            writer.writerow(out)


def write_md(path: Path, rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    best = min(rows, key=lambda r: float(r.get("mean_ms", 1e18))) if rows else {}
    baseline = None
    for row in rows:
        if str(row.get("compiler")) == "gcc" and str(row.get("fast_math")) == "1" and str(row.get("lto")) == "0":
            baseline = row
            break
    baseline_ms = float(baseline.get("mean_ms", 0.0)) if baseline else 0.0
    lines = [
        "# NCNN Phytium Build Benchmark",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Matrix CSV: `{args.matrix_csv}`",
        f"- Model: `{args.param}`",
        f"- Input tensors: `{args.input_bin}`",
        f"- Threads / packing: `{args.threads}` / `{args.packing}`",
        f"- Runs / warmup: `{args.runs}` / `{args.warmup}`",
        "",
        "| Compiler | Fast math | LTO | Mean ms | p50 | p95 | FPS | Speedup vs gcc-fast1-lto0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: (str(r.get("compiler")), str(r.get("fast_math")), str(r.get("lto")))):
        mean_ms = float(row.get("mean_ms", 0.0) or 0.0)
        speedup = baseline_ms / mean_ms if baseline_ms > 0.0 and mean_ms > 0.0 else 0.0
        lines.append(
            f"| {row.get('compiler')} | {row.get('fast_math')} | {row.get('lto')} | "
            f"{mean_ms:.4f} | {float(row.get('p50_ms', 0.0)):.4f} | "
            f"{float(row.get('p95_ms', 0.0)):.4f} | {float(row.get('fps_mean', 0.0)):.2f} | "
            f"{speedup:.4f}x |"
        )
    lines.extend(["", "## Decision", ""])
    if best:
        lines.append(
            f"- Best build row: compiler=`{best.get('compiler')}`, fast_math=`{best.get('fast_math')}`, "
            f"lto=`{best.get('lto')}`, mean={float(best.get('mean_ms', 0.0)):.4f} ms."
        )
    lines.append("- Build flags affect final claims only after tensor consistency and COCO subset gates pass.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for row in load_matrix(Path(args.matrix_csv)):
        if row.get("status") != "pass":
            continue
        rows.append(run_bench(row, args))
    report = {
        "timestamp": time.strftime("%F %T"),
        "rows": rows,
        "best": min(rows, key=lambda r: float(r.get("mean_ms", 1e18))) if rows else {},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, args)
    print(f"build benchmark json: {args.json}")
    print(f"build benchmark csv: {args.csv}")
    print(f"build benchmark md: {args.md}")


if __name__ == "__main__":
    main()

