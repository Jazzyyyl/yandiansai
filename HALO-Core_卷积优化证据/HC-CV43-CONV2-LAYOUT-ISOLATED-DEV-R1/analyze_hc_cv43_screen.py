#!/usr/bin/env python3
"""Analyze the pre-registered HC-CV43 layout-isolated conv2 screen."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def cv_pct(values: list[float]) -> float:
    return 100.0 * statistics.stdev(values) / statistics.fmean(values) if len(values) > 1 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--experiment-id", default="HC-CV43-CONV2-LAYOUT-ISOLATED-DEV-R1")
    parser.add_argument("--file-prefix", default="HC-CV43-LAYOUT-ISOLATED-CONV2")
    parser.add_argument("--title", default="HC-CV43 layout-isolated outlined conv2 H10 screen")
    parser.add_argument("--select-decision", default="SELECT_LAYOUT_ISOLATED_CONV2_SCREEN")
    parser.add_argument("--drop-decision", default="DROP_LAYOUT_ISOLATED_CONV2_SCREEN")
    args = parser.parse_args()
    out = args.out_dir
    valid_attempts: list[int] = []
    with (out / "attempt_index.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "VALID":
                valid_attempts.append(int(row["attempt"]))
    if len(valid_attempts) != 5:
        raise RuntimeError(f"expected five valid attempts, found {len(valid_attempts)}")

    routes = ("parent", "control", "candidate")
    data: dict[str, list[dict[str, float]]] = {route: [] for route in routes}
    paired_rows: list[dict[str, float | int]] = []
    for valid_block, attempt in enumerate(valid_attempts, 1):
        directory = out / "raw" / f"attempt{attempt:02d}"
        row: dict[str, dict[str, float]] = {}
        for route in routes:
            payload = json.loads((directory / f"{route}.json").read_text(encoding="utf-8"))
            metrics = {key: float(payload[key]) for key in ("mean_ms", "p50_ms", "p95_ms")}
            data[route].append(metrics)
            row[route] = metrics
        paired_rows.append({
            "valid_block": valid_block,
            "attempt": attempt,
            "parent_minus_control_mean_ms": row["parent"]["mean_ms"] - row["control"]["mean_ms"],
            "control_minus_candidate_mean_ms": row["control"]["mean_ms"] - row["candidate"]["mean_ms"],
            "control_minus_candidate_p95_ms": row["control"]["p95_ms"] - row["candidate"]["p95_ms"],
            "parent_minus_candidate_mean_ms": row["parent"]["mean_ms"] - row["candidate"]["mean_ms"],
        })

    with (out / f"{args.file_prefix}-SCREEN-PAIRED-R1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)

    savings = [float(row["control_minus_candidate_mean_ms"]) for row in paired_rows]
    p95_savings = [float(row["control_minus_candidate_p95_ms"]) for row in paired_rows]
    neutral = [float(row["parent_minus_control_mean_ms"]) for row in paired_rows]
    trimmed_saving = statistics.fmean(sorted(savings)[1:-1])
    route_summary = {}
    for route in routes:
        means = [row["mean_ms"] for row in data[route]]
        route_summary[route] = {
            "mean_of_restart_means_ms": statistics.fmean(means),
            "median_restart_mean_ms": statistics.median(means),
            "cv_pct": cv_pct(means),
        }

    gates = {
        "correctness": (out / "correctness" / "PASS.txt").exists(),
        "trace": (out / "trace" / "PASS.txt").exists(),
        "disassembly": (out / "disassembly" / "PASS.txt").exists(),
        "five_valid_pairs": len(valid_attempts) == 5,
        "median_mean_saving_gte_0p15": statistics.median(savings) >= 0.15,
        "trimmed_mean_saving_gte_0p15": trimmed_saving >= 0.15,
        "wins_gte_4_of_5": sum(value > 0 for value in savings) >= 4,
        "median_p95_nonnegative": statistics.median(p95_savings) >= 0.0,
        "all_route_cv_lte_1p5": all(summary["cv_pct"] <= 1.5 for summary in route_summary.values()),
        "control_neutral_abs_median_lte_0p15": abs(statistics.median(neutral)) <= 0.15,
    }
    decision = args.select_decision if all(gates.values()) else args.drop_decision
    report = {
        "experiment_id": args.experiment_id,
        "decision": decision,
        "valid_attempts": valid_attempts,
        "route_summary": route_summary,
        "effects": {
            "control_minus_candidate_median_mean_ms": statistics.median(savings),
            "control_minus_candidate_trimmed_mean_ms": trimmed_saving,
            "control_minus_candidate_mean_of_paired_ms": statistics.fmean(savings),
            "control_minus_candidate_wins": sum(value > 0 for value in savings),
            "control_minus_candidate_median_p95_ms": statistics.median(p95_savings),
            "parent_minus_control_median_mean_ms": statistics.median(neutral),
            "parent_minus_candidate_median_mean_ms": statistics.median(
                [float(row["parent_minus_candidate_mean_ms"]) for row in paired_rows]
            ),
        },
        "gates": gates,
        "invalid_attempts_preserved": sum(
            1 for line in (out / "attempt_index.csv").read_text(encoding="utf-8").splitlines()[1:]
            if line and ",VALID," not in line
        ),
    }
    (out / f"{args.file_prefix}-SCREEN-R1.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "decision.txt").write_text(decision + "\n", encoding="utf-8")
    lines = [
        f"# {args.title}", "",
        f"- Decision: `{decision}`",
        f"- Control -> candidate paired median saving: `{statistics.median(savings):.6f} ms`",
        f"- Control -> candidate 20% trimmed saving: `{trimmed_saving:.6f} ms`",
        f"- Mean of paired savings: `{statistics.fmean(savings):.6f} ms`",
        f"- Wins: `{sum(value > 0 for value in savings)}/5`",
        f"- Paired P95 median saving: `{statistics.median(p95_savings):.6f} ms`",
        f"- Parent -> same-binary control median: `{statistics.median(neutral):.6f} ms`",
        "", "## Gates", "",
    ]
    lines.extend(f"- `{name}`: `{value}`" for name, value in gates.items())
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
