#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


PHASE_ARMS = {
    "strict": ["pytorch", "ort", "ncnn_stock_original", "halo_original"],
    "deployment": [
        "ncnn_original_prod",
        "halo_stock_p0",
        "halo_stock_p1",
        "halo_flags00",
        "halo_flags10",
        "halo_flags11",
    ],
}


def get_metrics(report: dict) -> dict[str, float]:
    if "latency" in report:
        node = report["latency"]
        return {key: float(node[key]) for key in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")}
    return {key: float(report[key]) for key in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")}


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    means = [row["mean_ms"] for row in rows]
    mean = statistics.fmean(means)
    return {
        "valid_restarts": len(rows),
        "restart_mean_ms": mean,
        "restart_median_ms": statistics.median(means),
        "restart_min_ms": min(means),
        "restart_max_ms": max(means),
        "restart_std_ms": statistics.pstdev(means),
        "restart_cv_percent": statistics.pstdev(means) / mean * 100.0,
        "mean_of_p50_ms": statistics.fmean(row["p50_ms"] for row in rows),
        "mean_of_p95_ms": statistics.fmean(row["p95_ms"] for row in rows),
    }


def valid_attempts(phase_dir: Path) -> list[int]:
    with (phase_dir / "attempt_index.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["attempt"]) for row in rows if row["status"] == "VALID"]


def comparison(control: dict, candidate: dict) -> dict[str, float]:
    c = control["restart_mean_ms"]
    n = candidate["restart_mean_ms"]
    return {
        "control_ms": c,
        "candidate_ms": n,
        "saving_ms": c - n,
        "speedup": c / n,
        "reduction_percent": (c - n) / c * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-dir", required=True)
    args = parser.parse_args()
    root = Path(args.formal_dir)
    report: dict = {"schema_version": 1, "experiment_id": "HC-REVIEW-R1-CROSS-FRAMEWORK", "phases": {}}
    flat_rows = []

    for phase, arms in PHASE_ARMS.items():
        phase_dir = root / phase
        attempts = valid_attempts(phase_dir)
        arm_reports = {}
        for arm in arms:
            values = []
            for attempt in attempts:
                path = phase_dir / f"attempt{attempt:02d}" / f"{arm}.json"
                values.append(get_metrics(json.loads(path.read_text(encoding="utf-8"))))
            arm_reports[arm] = aggregate(values)
            flat_rows.append({"phase": phase, "arm": arm, **arm_reports[arm]})
        phase_report: dict = {"valid_attempts": attempts, "arms": arm_reports, "comparisons": {}}
        if phase == "strict":
            phase_report["comparisons"] = {
                "pytorch_to_ort": comparison(arm_reports["pytorch"], arm_reports["ort"]),
                "pytorch_to_ncnn_stock": comparison(arm_reports["pytorch"], arm_reports["ncnn_stock_original"]),
                "ort_to_ncnn_stock": comparison(arm_reports["ort"], arm_reports["ncnn_stock_original"]),
                "ncnn_stock_to_halo_runtime_on_original_graph": comparison(
                    arm_reports["ncnn_stock_original"], arm_reports["halo_original"]
                ),
            }
        else:
            phase_report["comparisons"] = {
                "packing_parameter_gain_on_halo_graph": comparison(arm_reports["halo_stock_p0"], arm_reports["halo_stock_p1"]),
                "stock_to_cumulative_runtime_flags_off": comparison(arm_reports["halo_stock_p1"], arm_reports["halo_flags00"]),
                "hc39_isolated_on_current_runtime": comparison(arm_reports["halo_flags00"], arm_reports["halo_flags10"]),
                "hc44_isolated_on_hc39_parent": comparison(arm_reports["halo_flags10"], arm_reports["halo_flags11"]),
                "stock_tuned_to_final_halo_runtime_same_graph": comparison(arm_reports["halo_stock_p1"], arm_reports["halo_flags11"]),
                "original_stock_prod_to_final_halo_composite": comparison(arm_reports["ncnn_original_prod"], arm_reports["halo_flags11"]),
            }
        report["phases"][phase] = phase_report

    cv_gate = all(row["valid_restarts"] == 5 and row["restart_cv_percent"] <= 2.0 for row in flat_rows)
    report["gates"] = {"five_valid_restarts_per_arm": all(row["valid_restarts"] == 5 for row in flat_rows), "restart_cv_le_2_percent": cv_gate}
    report["decision"] = "PASS_TIMING_MATRIX" if all(report["gates"].values()) else "FAIL_TIMING_MATRIX"
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fieldnames = ["phase", "arm", "valid_restarts", "restart_mean_ms", "restart_median_ms", "restart_min_ms", "restart_max_ms", "restart_std_ms", "restart_cv_percent", "mean_of_p50_ms", "mean_of_p95_ms"]
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)

    lines = ["# HC-REVIEW-R1 横向测速结果", "", f"结论：**{report['decision']}**。", ""]
    for phase in ("strict", "deployment"):
        lines.extend([f"## {phase}", "", "| arm | mean ms | p50 ms | p95 ms | restart CV |", "|---|---:|---:|---:|---:|"])
        for arm, row in report["phases"][phase]["arms"].items():
            lines.append(f"| {arm} | {row['restart_mean_ms']:.6f} | {row['mean_of_p50_ms']:.6f} | {row['mean_of_p95_ms']:.6f} | {row['restart_cv_percent']:.3f}% |")
        lines.extend(["", "### 成对差值", "", "| comparison | saving ms | speedup | reduction |", "|---|---:|---:|---:|"])
        for name, row in report["phases"][phase]["comparisons"].items():
            lines.append(f"| {name} | {row['saving_ms']:.6f} | {row['speedup']:.6f}× | {row['reduction_percent']:.3f}% |")
        lines.append("")
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(report["decision"])


if __name__ == "__main__":
    main()

