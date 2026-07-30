#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ARMS = ("stock", "flags00", "flags10", "flags11")
EVENTS = ("cycles", "instructions", "cache-references", "cache-misses", "context-switches", "cpu-migrations", "page-faults")


def read_perf(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 3 or row[2] not in EVENTS or row[0].startswith("<"):
                continue
            values[row[2]] = float(row[0])
    missing = [event for event in EVENTS if event not in values]
    if missing:
        raise ValueError(f"{path}: missing events {missing}")
    values["ipc"] = values["instructions"] / values["cycles"]
    values["cache_miss_rate_percent"] = values["cache-misses"] / values["cache-references"] * 100.0
    values["cycles_per_input"] = values["cycles"] / 100.0
    values["instructions_per_input"] = values["instructions"] / 100.0
    return values


def change(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    keys = ("cycles", "instructions", "ipc", "cache-references", "cache-misses", "cache_miss_rate_percent",
            "context-switches", "cpu-migrations", "page-faults")
    return {
        f"{key}_change_percent": (after[key] - before[key]) / before[key] * 100.0
        for key in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    arms = {arm: read_perf(args.dir / f"{arm}.perf.csv") for arm in ARMS}
    comparisons = {
        "stock_to_cumulative_flags00": change(arms["stock"], arms["flags00"]),
        "flags00_to_hc39": change(arms["flags00"], arms["flags10"]),
        "hc39_to_hc39_hc44": change(arms["flags10"], arms["flags11"]),
        "stock_to_final": change(arms["stock"], arms["flags11"]),
    }
    report = {
        "schema_version": 1,
        "experiment_id": "HC-REVIEW-R1-FINAL-MODEL-PERF",
        "status": "PASS",
        "protocol": "perf stat -x, -r 5; fixed100; warmup10; CPU0-7; default precision; same final model",
        "arms": arms,
        "comparisons": comparisons,
    }
    (args.dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 最终模型 Phytium PMU 结果",
        "",
        "| arm | cycles/input | instructions/input | IPC | cache miss rate | context switches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, row in arms.items():
        lines.append(f"| {arm} | {row['cycles_per_input']:.0f} | {row['instructions_per_input']:.0f} | {row['ipc']:.4f} | {row['cache_miss_rate_percent']:.3f}% | {row['context-switches']:.0f} |")
    lines += ["", "## 相邻变化", "", "| comparison | cycles | instructions | IPC | miss rate |", "|---|---:|---:|---:|---:|"]
    for name, row in comparisons.items():
        lines.append(f"| {name} | {row['cycles_change_percent']:+.3f}% | {row['instructions_change_percent']:+.3f}% | {row['ipc_change_percent']:+.3f}% | {row['cache_miss_rate_percent_change_percent']:+.3f}% |")
    (args.dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("PASS")


if __name__ == "__main__":
    main()

