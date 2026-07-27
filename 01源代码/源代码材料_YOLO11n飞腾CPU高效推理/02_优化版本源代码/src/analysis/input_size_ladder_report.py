from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize input-size ladder accuracy/performance results")
    parser.add_argument("--csv", default="results/raw_csv/input_size_ladder.csv")
    parser.add_argument("--sizes", default="640,576,512")
    parser.add_argument("--log-dir", default="results/logs")
    parser.add_argument("--json", default="results/json/input_size_ladder_summary.json")
    parser.add_argument("--md", default="docs/report/input_size_ladder_exploration.md")
    return parser.parse_args()


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return fallback


def parse_sizes(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_note(log_dir: Path, size: int) -> str:
    path = log_dir / f"val_coco_val2017_500_img{size}_yolo11n_ncnn_fp32.log"
    if not path.exists():
        return "log missing"
    text = path.read_text(encoding="utf-8", errors="replace")
    if "总线错误" in text or "Bus error" in text:
        return "failed with bus error"
    if "validation failed" in text.lower():
        return "validation failed"
    return "completed log present"


def summarize(args: argparse.Namespace) -> Dict[str, Any]:
    expected = parse_sizes(args.sizes)
    raw_rows = read_rows(Path(args.csv))
    by_size: Dict[int, Dict[str, Any]] = {}
    for row in raw_rows:
        size = int(fnum(row.get("input_size"), -1))
        if size <= 0:
            continue
        by_size[size] = {
            "input_size": size,
            "status": "measured",
            "map50": fnum(row.get("map50")),
            "map5095": fnum(row.get("map5095")),
            "preprocess_ms": fnum(row.get("preprocess_ms")),
            "inference_ms": fnum(row.get("inference_ms")),
            "postprocess_ms": fnum(row.get("postprocess_ms")),
            "total_ms": fnum(row.get("total_ms")),
            "fps": fnum(row.get("fps")),
            "note": row.get("notes", ""),
        }
    for size in expected:
        if size not in by_size:
            by_size[size] = {
                "input_size": size,
                "status": "failed",
                "map50": 0.0,
                "map5095": 0.0,
                "preprocess_ms": 0.0,
                "inference_ms": 0.0,
                "postprocess_ms": 0.0,
                "total_ms": 0.0,
                "fps": 0.0,
                "note": log_note(Path(args.log_dir), size),
            }
    rows = [by_size[size] for size in sorted(by_size)]
    baseline = by_size.get(640, {})
    baseline_total = fnum(baseline.get("total_ms"))
    baseline_map50 = fnum(baseline.get("map50"))
    for row in rows:
        total = fnum(row.get("total_ms"))
        row["speedup_vs_640"] = baseline_total / total if total > 0 and baseline_total > 0 else 0.0
        row["map50_delta_vs_640"] = fnum(row.get("map50")) - baseline_map50
    viable = [
        row
        for row in rows
        if int(row["input_size"]) != 640
        and row["status"] == "measured"
        and row["map50_delta_vs_640"] >= -0.01
        and row["speedup_vs_640"] >= 1.05
    ]
    decision = "candidate_input_size_route" if viable else "reject_dynamic_input_for_current_ncnn_export"
    return {
        "timestamp": time.strftime("%F %T"),
        "source_csv": args.csv,
        "expected_sizes": expected,
        "rows": rows,
        "decision": decision,
        "decision_reason": (
            "At least one non-640 input size passed the accuracy and speed gates."
            if viable
            else "Non-640 NCNN validation either collapses accuracy, slows down heavily, or fails with bus error."
        ),
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Input Size Ladder Exploration",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Results",
        "",
        "| Size | Status | mAP50 | mAP50-95 | Total ms | FPS | Speedup vs 640 | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['input_size']} | {row['status']} | {float(row['map50']):.6f} | "
            f"{float(row['map5095']):.6f} | {float(row['total_ms']):.3f} | "
            f"{float(row['fps']):.3f} | {float(row['speedup_vs_640']):.3f}x | {row['note']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{report['decision']}`.",
            f"- Reason: {report['decision_reason']}",
            "- This result means input-size adaptation should not be claimed as a core innovation for the current fixed NCNN export.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = summarize(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"input size ladder json: {args.json}")
    print(f"input size ladder md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

