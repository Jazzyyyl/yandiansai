from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown summaries from benchmark CSV files")
    parser.add_argument("--input-dir", default="results/raw_csv")
    parser.add_argument("--output", default="results/figures/benchmark_summary.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    rows = []
    for csv_path in sorted(input_dir.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["_file"] = csv_path.name
                rows.append(row)

    groups = defaultdict(list)
    for row in rows:
        key = (row.get("model", ""), row.get("engine", ""), row.get("precision", ""), row.get("threads", ""))
        try:
            groups[key].append(float(row.get("total_ms", "0") or 0))
        except ValueError:
            pass

    lines = ["# Benchmark Summary", "", "| Model | Engine | Precision | Threads | Runs | Mean ms | FPS |", "|---|---|---|---:|---:|---:|---:|"]
    for (model, engine, precision, threads), values in sorted(groups.items()):
        if not values:
            continue
        mean = sum(values) / len(values)
        fps = 1000.0 / mean if mean > 0 else 0.0
        lines.append(f"| {Path(model).name} | {engine} | {precision} | {threads} | {len(values)} | {mean:.2f} | {fps:.2f} |")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary: {output}")


if __name__ == "__main__":
    main()

