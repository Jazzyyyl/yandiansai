from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark NCNN runtime options for one model")
    parser.add_argument("--bench", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--input-bin", default="")
    parser.add_argument("--threads-list", default="1,2,4,6,8")
    parser.add_argument("--packing-list", default="0,1")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json", default="results/json/ncnn_runtime_options_yolo11n.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_runtime_options_yolo11n.csv")
    parser.add_argument("--md", default="docs/report/ncnn_runtime_options.md")
    return parser.parse_args()


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def run_one(args: argparse.Namespace, threads: int, packing: int) -> Dict[str, Any]:
    command = [
        args.bench,
        "--param",
        args.param,
        "--bin",
        args.bin,
        "--input-size",
        str(args.input_size),
        "--threads",
        str(threads),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--packing",
        str(packing),
    ]
    if args.input_bin:
        command.extend(["--input-bin", args.input_bin])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data["command"] = " ".join(command)
    return data


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "param",
        "bin",
        "input_size",
        "input_bin",
        "input_samples",
        "threads",
        "packing",
        "warmup",
        "runs",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "fps_mean",
        "output_shape",
        "command",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["output_shape"] = json.dumps(out.get("output_shape", []))
            writer.writerow(out)


def write_md(path: Path, rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    best = min(rows, key=lambda r: float(r.get("mean_ms", 1e18))) if rows else {}
    lines = [
        "# NCNN Runtime Options Matrix",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Model: `{args.param}`",
        f"- Input tensors: `{args.input_bin}`" if args.input_bin else "- Input tensors: synthetic constant tensor",
        f"- Runs per row: {args.runs}",
        "- Purpose: identify whether NCNN packing layout and thread count are the real CPU-side bottleneck controls.",
        "",
        "## Results",
        "",
        "| Packing | Threads | Mean ms | p50 | p95 | FPS |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: (str(r.get("packing")), int(r.get("threads", 0)))):
        lines.append(
            f"| {row.get('packing')} | {row.get('threads')} | {float(row.get('mean_ms', 0.0)):.3f} | "
            f"{float(row.get('p50_ms', 0.0)):.3f} | {float(row.get('p95_ms', 0.0)):.3f} | "
            f"{float(row.get('fps_mean', 0.0)):.2f} |"
        )
    lines.extend(["", "## Decision", ""])
    if best:
        lines.append(
            f"- Best runtime option: packing=`{best.get('packing')}`, threads=`{best.get('threads')}`, "
            f"{float(best.get('mean_ms', 0.0)):.3f} ms/img."
        )
    lines.extend(
        [
            "- If packing=true wins clearly, the next innovation point is platform-aware NCNN layout selection.",
            "- If packing has little effect, focus next on structure-level compute reduction or native wrapper removal.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for packing in parse_int_list(args.packing_list):
        for threads in parse_int_list(args.threads_list):
            rows.append(run_one(args, threads, packing))
    report = {
        "timestamp": time.strftime("%F %T"),
        "rows": rows,
        "best": min(rows, key=lambda r: float(r.get("mean_ms", 1e18))) if rows else {},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, args)
    print(f"runtime options json: {args.json}")
    print(f"runtime options csv: {args.csv}")
    print(f"runtime options md: {args.md}")


if __name__ == "__main__":
    main()

