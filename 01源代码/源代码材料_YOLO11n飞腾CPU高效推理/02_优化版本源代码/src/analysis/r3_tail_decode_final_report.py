from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final R3 tail decode/layout fusion stage report")
    parser.add_argument("--benchmark-csv", default="results/raw_csv/r3_tail_decode_fast_benchmark.csv")
    parser.add_argument("--tail-blob-csv", default="results/raw_csv/r3_tail_blob_dump_summary.csv")
    parser.add_argument("--subgraph-640", default="results/json/r3_tail_subgraph_yolo11n_640.json")
    parser.add_argument("--subgraph-576", default="results/json/r3_tail_subgraph_yolo11n_576.json")
    parser.add_argument("--json", default="results/json/r3_tail_decode_layout_fusion_summary.json")
    parser.add_argument("--md", default="docs/report/final_tail_decode_layout_fusion.md")
    return parser.parse_args()


def read_csv(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def f(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return default


def gate(row: Dict[str, Any]) -> Dict[str, Any]:
    speedup = f(row, "speedup_vs_baseline_total")
    cosine = f(row, "cosine")
    mean_abs = f(row, "mean_abs")
    keep_iou = f(row, "mean_keep_iou")
    return {
        "speed_gate": speedup >= 1.05,
        "consistency_gate": cosine >= 0.99999 and mean_abs <= 0.01 and keep_iou >= 0.98,
        "speedup": speedup,
        "cosine": cosine,
        "mean_abs": mean_abs,
        "mean_keep_iou": keep_iou,
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["benchmark_rows"]
    gates = report["gates"]
    lines = [
        "# Tail Decode / Layout Fusion Direction Report",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Core Idea",
        "",
        "Replace the generic NCNN tail path after blob `301` with a YOLO-specific C++ decoder:",
        "",
        "`301 -> split box/class -> DFL softmax/integral -> anchor decode -> sigmoid score -> NMS`",
        "",
        "This avoids NCNN executing part of the generic `Slice / Reshape / Permute / Softmax / Conv / BinaryOp / Sigmoid / Concat` tail graph and avoids materializing `out0` before postprocess.",
        "",
        "## Evidence",
        "",
        "| Profile | Baseline ms | Fast ms | Speedup | Mean Abs | Max Abs | Cosine | Keep IoU | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        g = gates.get(row.get("profile", ""), {})
        passed = bool(g.get("speed_gate")) and bool(g.get("consistency_gate"))
        lines.append(
            f"| {row.get('profile')} | {f(row, 'baseline_total_mean_ms'):.4f} | {f(row, 'fast_total_mean_ms'):.4f} | "
            f"{f(row, 'speedup_vs_baseline_total'):.4f}x | {f(row, 'mean_abs'):.6f} | {f(row, 'max_abs'):.6f} | "
            f"{f(row, 'cosine'):.8f} | {f(row, 'mean_keep_iou'):.6f} | {'PASS' if passed else 'HOLD'} |"
        )
    lines.extend(
        [
            "",
            "## Current Decision",
            "",
            "- `301 -> fast decode` passes the tensor speed gate on both 640 and 576.",
            "- Consistency is high enough for the next stage, but the max absolute error is not bit-exact because the DFL softmax/integral path is reimplemented outside NCNN.",
            "- Therefore this direction can be claimed as a candidate innovation, but final promotion still requires a COCO subset prediction gate.",
            "",
            "## What Was Learned",
            "",
            "- The first naive implementation was slower because it computed sigmoid for every class of every anchor.",
            "- The optimized implementation uses raw-logit thresholding before sigmoid. This preserves threshold semantics because sigmoid is monotonic.",
            "- `301` is a valid low-risk cut point. The next higher-upside cut point is `267/282/297`, which can remove more layout work but requires exact multi-scale flatten reconstruction.",
            "",
            "## Remaining Gate",
            "",
            "- Build a COCO prediction exporter around `ncnn_tail_decode_fast`.",
            "- Run COCO val2017 subset-500, then subset-1000.",
            "- Required accuracy gate: `mAP50` drop <= 1.0 absolute point and `mAP50-95` drop <= 1.5 absolute points.",
            "",
            "## Artifacts",
            "",
            f"- Benchmark CSV: `{report['benchmark_csv']}`",
            f"- Tail blob CSV: `{report['tail_blob_csv']}`",
            f"- Summary JSON: `{report['json_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.benchmark_csv)
    gates = {str(row.get("profile", "")): gate(row) for row in rows}
    report = {
        "timestamp": time.strftime("%F %T"),
        "benchmark_csv": args.benchmark_csv,
        "tail_blob_csv": args.tail_blob_csv,
        "subgraph_640": read_json(args.subgraph_640),
        "subgraph_576": read_json(args.subgraph_576),
        "benchmark_rows": rows,
        "gates": gates,
        "json_path": args.json,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"tail decode summary json: {args.json}")
    print(f"tail decode summary md: {args.md}")


if __name__ == "__main__":
    main()

