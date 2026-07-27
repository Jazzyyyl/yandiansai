from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Readiness gate for COCO evaluation of tail decode fast path")
    parser.add_argument("--benchmark-csv", default="results/raw_csv/r3_tail_decode_fast_benchmark.csv")
    parser.add_argument("--json", default="results/json/r3_tail_decode_accuracy_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_tail_decode_accuracy_gate.csv")
    parser.add_argument("--md", default="docs/report/r3_tail_decode_accuracy_gate.md")
    return parser.parse_args()


def read_rows(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def val(row: Dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except Exception:
        return 0.0


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["profile", "speedup", "cosine", "mean_abs", "mean_keep_iou", "pre_accuracy_gate", "coco_map_status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: List[Dict[str, Any]], json_path: str, csv_path: str) -> None:
    lines = [
        "# R3 Tail Decode Accuracy Gate",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Pre-Accuracy Gate",
        "",
        "| Profile | Speedup | Cosine | Mean Abs | Keep IoU | Pre Gate | COCO mAP Status |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['profile']} | {float(row['speedup']):.4f}x | {float(row['cosine']):.8f} | "
            f"{float(row['mean_abs']):.6f} | {float(row['mean_keep_iou']):.6f} | {row['pre_accuracy_gate']} | {row['coco_map_status']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This script is a readiness gate, not a COCO mAP substitute.",
            "- The fast path is implemented in the native C++ runner, so a COCO prediction exporter is still required before true mAP can be measured.",
            "- Because the fast path reimplements DFL and sigmoid, final reporting must include COCO subset-500/subset-1000 once the exporter exists.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{json_path}`",
            f"- CSV: `{csv_path}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    src = read_rows(args.benchmark_csv)
    rows: List[Dict[str, Any]] = []
    for row in src:
        speedup = val(row, "speedup_vs_baseline_total")
        cosine = val(row, "cosine")
        mean_abs = val(row, "mean_abs")
        keep_iou = val(row, "mean_keep_iou")
        pre_gate = speedup >= 1.05 and cosine >= 0.99999 and mean_abs <= 0.01 and keep_iou >= 0.98
        rows.append(
            {
                "profile": row.get("profile", ""),
                "speedup": speedup,
                "cosine": cosine,
                "mean_abs": mean_abs,
                "mean_keep_iou": keep_iou,
                "pre_accuracy_gate": "PASS" if pre_gate else "HOLD",
                "coco_map_status": "PENDING_EXPORTER",
            }
        )
    report = {
        "timestamp": time.strftime("%F %T"),
        "benchmark_csv": args.benchmark_csv,
        "rows": rows,
        "note": "This is a readiness gate. Full COCO mAP requires a native prediction exporter for the fast path.",
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, args.json, args.csv)
    print(f"accuracy gate json: {args.json}")
    print(f"accuracy gate csv: {args.csv}")
    print(f"accuracy gate md: {args.md}")


if __name__ == "__main__":
    main()

