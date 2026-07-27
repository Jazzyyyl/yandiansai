from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.common.metrics import append_csv, now_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize thread scan results from video benchmark matrix")
    parser.add_argument("--json-input", default="results/json/video_benchmark_real_final.json")
    parser.add_argument("--csv-input", default="results/raw_csv/video_benchmark_real_final.csv")
    parser.add_argument("--fallback-json", default="results/json/video_benchmark_real.json")
    parser.add_argument("--json", default="results/json/thread_affinity_optimization.json")
    parser.add_argument("--csv", default="results/raw_csv/thread_affinity_optimization.csv")
    parser.add_argument("--md", default="docs/report/thread_affinity_optimization.md")
    return parser.parse_args()


def to_float(value: Any) -> float:
    try:
        if value == "" or value is None:
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def choose_json(path: Path, fallback: Path) -> Path:
    if path.exists():
        return path
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"no benchmark summary JSON found: {path} or {fallback}")


def mean(values: List[float]) -> float:
    return statistics.mean(values) if values else 0.0


def group_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped[
            (
                str(row.get("candidate", "")),
                str(row.get("engine", "")),
                str(row.get("precision", "")),
                str(row.get("threads", "")),
            )
        ].append(row)
    out: List[Dict[str, Any]] = []
    for (candidate, engine, precision, threads), group in grouped.items():
        mean_ms_values = [to_float(r.get("mean_ms")) for r in group if to_float(r.get("mean_ms")) > 0]
        p95_values = [to_float(r.get("p95_ms")) for r in group if to_float(r.get("p95_ms")) > 0]
        cpu_values = [to_float(r.get("cpu_avg")) for r in group if to_float(r.get("cpu_avg")) > 0]
        mem_values = [to_float(r.get("peak_mem_mb")) for r in group if to_float(r.get("peak_mem_mb")) > 0]
        avg_ms = mean(mean_ms_values)
        out.append(
            {
                "candidate": candidate,
                "engine": engine,
                "precision": precision,
                "threads": int(threads) if threads.isdigit() else threads,
                "repeats": len(group),
                "mean_ms": avg_ms,
                "p95_ms": mean(p95_values),
                "fps": 1000.0 / avg_ms if avg_ms > 0 else 0.0,
                "cpu_avg": mean(cpu_values),
                "peak_mem_mb": mean(mem_values),
            }
        )
    return sorted(out, key=lambda r: (str(r["candidate"]), int(r["threads"]) if str(r["threads"]).isdigit() else 0))


def write_markdown(path: Path, source_json: Path, rows: List[Dict[str, Any]]) -> None:
    lines = [
        "# Thread and Runtime Parameter Optimization",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Source JSON: `{source_json}`",
        "- Thread scan compares the same source, resolution, confidence threshold, and candidate set.",
        "- CPU affinity is not forced in the current loop; this report records thread count only.",
        "",
        "## Thread Scan",
        "",
        "| Candidate | Engine | Precision | Threads | Repeats | Mean ms/frame | p95 | FPS | CPU avg | Peak MB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['candidate']} | {row['engine']} | {row['precision']} | {row['threads']} | {row['repeats']} | "
            f"{row['mean_ms']:.2f} | {row['p95_ms']:.2f} | {row['fps']:.2f} | {row['cpu_avg']:.2f} | {row['peak_mem_mb']:.2f} |"
        )
    best_by_candidate: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        current = best_by_candidate.get(str(row["candidate"]))
        if current is None or float(row["mean_ms"]) < float(current["mean_ms"]):
            best_by_candidate[str(row["candidate"])] = row
    lines.extend(["", "## Selected Thread Counts", ""])
    if best_by_candidate:
        for candidate, row in sorted(best_by_candidate.items()):
            lines.append(
                f"- `{candidate}`: threads={row['threads']}, {row['mean_ms']:.2f} ms/frame, {row['fps']:.2f} FPS."
            )
    else:
        lines.append("- No successful rows found yet.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_json = choose_json(Path(args.json_input), Path(args.fallback_json))
    data = __import__("json").loads(source_json.read_text(encoding="utf-8"))
    rows = group_rows(list(data.get("rows", [])))
    report = {
        "run_id": now_id(),
        "timestamp": time.strftime("%F %T"),
        "source_json": str(source_json),
        "rows": rows,
    }
    write_json(args.json, report)
    append_csv(
        args.csv,
        rows,
        ["candidate", "engine", "precision", "threads", "repeats", "mean_ms", "p95_ms", "fps", "cpu_avg", "peak_mem_mb"],
    )
    write_markdown(Path(args.md), source_json, rows)
    print(f"thread optimization json: {args.json}")
    print(f"thread optimization csv: {args.csv}")
    print(f"thread optimization md: {args.md}")


if __name__ == "__main__":
    main()

