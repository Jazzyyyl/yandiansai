#!/usr/bin/env python3
"""Analyze HC-CV46 conv4 Winograd-F63 N-axis parallel screen."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


ROUTES = ("parent", "c0", "t32", "t48", "t64", "t92")
CANDIDATES = ("t32", "t48", "t64", "t92")
EXPECTED_GEOMETRY = {
    "c0": (0, 732, 1, 1),
    "t32": (32, 32, 23, 23),
    "t48": (48, 48, 16, 16),
    "t64": (64, 64, 12, 12),
    "t92": (92, 92, 8, 8),
}
TRACE_RE = re.compile(
    r"HC_CV46_CONV4_F63 tile_n=(\d+) M=(\d+) N=(\d+) K=(\d+) B=(\d+) "
    r"TILE_M=(\d+) TILE_N=(\d+) TILE_K=(\d+) nn_M=(\d+) nn_N=(\d+) nn_K=(\d+) "
    r"input_tasks=(\d+) output_tasks=(\d+) input_ns=(\d+) gemm_output_ns=(\d+)"
)


def cv_pct(values: list[float]) -> float:
    return 100.0 * statistics.stdev(values) / statistics.fmean(values) if len(values) > 1 else 0.0


def parse_phase(path: Path) -> tuple[dict[str, float | int], bool]:
    rows = []
    for match in TRACE_RE.finditer(path.read_text(encoding="utf-8")):
        values = [int(value) for value in match.groups()]
        rows.append(values)
    # ncnn_infer_bench emits ten warm-up and one hundred measured calls.
    measured = rows[-100:]
    if len(rows) < 110 or len(measured) != 100:
        raise RuntimeError(f"unexpected phase trace count for {path}: {len(rows)}")
    tile_n, _, _, _, _, _, tile_size, _, _, nn_n, _, input_tasks, output_tasks, _, _ = measured[0]
    expected = EXPECTED_GEOMETRY[path.stem]
    geometry_ok = all(
        row[0] == tile_n
        and row[1:9] == [8, 729, 16, 64, 8, tile_size, 16, 1]
        and row[9] == nn_n
        and row[10] == 1
        and row[11] == input_tasks
        and row[12] == output_tasks
        for row in measured
    ) and (tile_n, tile_size, input_tasks, output_tasks) == expected
    input_ms = [row[13] / 1_000_000.0 for row in measured]
    compute_ms = [row[14] / 1_000_000.0 for row in measured]
    totals = [a + b for a, b in zip(input_ms, compute_ms)]
    return {
        "trace_count_total": len(rows),
        "trace_count_measured": len(measured),
        "tile_n_env": tile_n,
        "TILE_N": tile_size,
        "nn_N": nn_n,
        "input_tasks": input_tasks,
        "output_tasks": output_tasks,
        "input_phase_median_ms": statistics.median(input_ms),
        "gemm_output_phase_median_ms": statistics.median(compute_ms),
        "total_instrumented_phase_median_ms": statistics.median(totals),
        "input_phase_share_percent": 100.0 * statistics.median(input_ms) / statistics.median(totals),
        "gemm_output_phase_share_percent": 100.0 * statistics.median(compute_ms) / statistics.median(totals),
    }, geometry_ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir

    valid_attempts = []
    with (out / "attempt_index.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] == "VALID":
                valid_attempts.append(int(row["attempt"]))
    if len(valid_attempts) != 5:
        raise RuntimeError(f"expected five valid attempts, found {len(valid_attempts)}")

    data: dict[str, list[dict[str, float]]] = {route: [] for route in ROUTES}
    paired_rows = []
    for valid_block, attempt in enumerate(valid_attempts, 1):
        directory = out / "raw" / f"attempt{attempt:02d}"
        row_data = {}
        for route in ROUTES:
            payload = json.loads((directory / f"{route}.json").read_text(encoding="utf-8"))
            metrics = {key: float(payload[key]) for key in ("mean_ms", "p50_ms", "p95_ms")}
            data[route].append(metrics)
            row_data[route] = metrics
        row = {
            "valid_block": valid_block,
            "attempt": attempt,
            "parent_minus_c0_mean_ms": row_data["parent"]["mean_ms"] - row_data["c0"]["mean_ms"],
        }
        for candidate in CANDIDATES:
            row[f"c0_minus_{candidate}_mean_ms"] = row_data["c0"]["mean_ms"] - row_data[candidate]["mean_ms"]
            row[f"c0_minus_{candidate}_p95_ms"] = row_data["c0"]["p95_ms"] - row_data[candidate]["p95_ms"]
        paired_rows.append(row)

    with (out / "HC-CV46-CONV4-W63-NPAR-SCREEN-PAIRED-R1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)

    route_summary = {}
    for route in ROUTES:
        means = [row["mean_ms"] for row in data[route]]
        route_summary[route] = {
            "mean_of_restart_means_ms": statistics.fmean(means),
            "median_restart_mean_ms": statistics.median(means),
            "cv_percent": cv_pct(means),
        }

    phase_summary = {}
    phase_geometry = {}
    for route in ("c0",) + CANDIDATES:
        phase_summary[route], phase_geometry[route] = parse_phase(out / "phase" / f"{route}.stderr")

    global_gates = {
        "correctness": (out / "correctness" / "PASS.txt").exists(),
        "trace_geometry": all(phase_geometry.values()),
        "five_valid_blocks": len(valid_attempts) == 5,
        "parent_c0_abs_median_lte_0p15": abs(statistics.median(
            [float(row["parent_minus_c0_mean_ms"]) for row in paired_rows]
        )) <= 0.15,
    }

    candidate_results = {}
    passing = []
    for candidate in CANDIDATES:
        savings = [float(row[f"c0_minus_{candidate}_mean_ms"]) for row in paired_rows]
        p95_savings = [float(row[f"c0_minus_{candidate}_p95_ms"]) for row in paired_rows]
        trimmed = statistics.fmean(sorted(savings)[1:-1])
        gates = {
            "median_mean_saving_gte_0p10": statistics.median(savings) >= 0.10,
            "trimmed_mean_saving_gte_0p10": trimmed >= 0.10,
            "wins_gte_4_of_5": sum(value > 0 for value in savings) >= 4,
            "median_p95_nonnegative": statistics.median(p95_savings) >= 0.0,
            "route_cv_lte_1p5": route_summary[candidate]["cv_percent"] <= 1.5,
        }
        candidate_results[candidate] = {
            "paired_mean_savings_ms": savings,
            "median_mean_saving_ms": statistics.median(savings),
            "trimmed_mean_saving_ms": trimmed,
            "mean_of_paired_savings_ms": statistics.fmean(savings),
            "wins": sum(value > 0 for value in savings),
            "median_p95_saving_ms": statistics.median(p95_savings),
            "gates": gates,
        }
        if all(global_gates.values()) and all(gates.values()):
            passing.append(candidate)

    selected = None
    if passing:
        ranked = sorted(passing, key=lambda name: candidate_results[name]["trimmed_mean_saving_ms"], reverse=True)
        selected = ranked[0]
        if len(ranked) > 1:
            best = candidate_results[ranked[0]]["trimmed_mean_saving_ms"]
            tied = [name for name in ranked if best - candidate_results[name]["trimmed_mean_saving_ms"] <= 0.02]
            if len(tied) > 1:
                selected = min(tied, key=lambda name: phase_summary[name]["output_tasks"])

    decision = f"SELECT_{selected.upper()}_FOR_FORMAL" if selected else "DROP_CONV4_W63_NPAR_SCREEN"
    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV46-CONV4-W63-NPAR-DEV-R1",
        "parent_id": "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3",
        "status": "PASS",
        "decision": decision,
        "selected_candidate": selected,
        "valid_attempts": valid_attempts,
        "route_summary": route_summary,
        "parent_c0_median_mean_ms": statistics.median(
            [float(row["parent_minus_c0_mean_ms"]) for row in paired_rows]
        ),
        "candidate_results": candidate_results,
        "phase_summary": phase_summary,
        "phase_geometry_pass": phase_geometry,
        "global_gates": global_gates,
        "invalid_attempts_preserved": sum(
            1 for line in (out / "attempt_index.csv").read_text(encoding="utf-8").splitlines()[1:]
            if line and ",VALID," not in line
        ),
    }
    (out / "HC-CV46-CONV4-W63-NPAR-SCREEN-R1.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "decision.txt").write_text(decision + "\n", encoding="utf-8")

    lines = [
        "# HC-CV46 conv4 Winograd-F63 N-axis parallel screen", "",
        f"- Decision: `{decision}`",
        f"- Selected candidate: `{selected}`",
        f"- Parent -> same-binary control median: `{report['parent_c0_median_mean_ms']:.6f} ms`",
        "", "## Candidate effects", "",
        "| Route | Median saving (ms) | Trimmed saving (ms) | Wins | P95 median saving (ms) |", 
        "|---|---:|---:|---:|---:|",
    ]
    for name in CANDIDATES:
        item = candidate_results[name]
        lines.append(
            f"| {name} | {item['median_mean_saving_ms']:.6f} | {item['trimmed_mean_saving_ms']:.6f} | "
            f"{item['wins']}/5 | {item['median_p95_saving_ms']:.6f} |"
        )
    lines.extend(["", "## Instrumented phase medians", "",
                  "| Route | TILE_N | Tasks | Input/pack (ms) | GEMM+output (ms) | Total (ms) |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name in ("c0",) + CANDIDATES:
        item = phase_summary[name]
        lines.append(
            f"| {name} | {item['TILE_N']} | {item['output_tasks']} | "
            f"{item['input_phase_median_ms']:.6f} | {item['gemm_output_phase_median_ms']:.6f} | "
            f"{item['total_instrumented_phase_median_ms']:.6f} |"
        )
    lines.extend(["", "## Global gates", ""])
    lines.extend(f"- `{name}`: `{value}`" for name, value in global_gates.items())
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
