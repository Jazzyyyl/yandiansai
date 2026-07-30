#!/usr/bin/env python3
import argparse
import json
import pathlib
import re
import statistics


ROUTES = ("parent", "c0", "c1", "c3")


def cv_percent(xs):
    return statistics.pstdev(xs) / statistics.mean(xs) * 100.0


def delta(blocks, left, right):
    mean = [float(b[left]["mean_ms"]) - float(b[right]["mean_ms"]) for b in blocks]
    p50 = [float(b[left]["p50_ms"]) - float(b[right]["p50_ms"]) for b in blocks]
    p95 = [float(b[left]["p95_ms"]) - float(b[right]["p95_ms"]) for b in blocks]
    return {
        "definition": "%s minus %s; positive means %s is faster" % (left, right, right),
        "mean_savings_ms": mean,
        "mean_saving_median_ms": statistics.median(mean),
        "mean_saving_20pct_trimmed_ms": statistics.mean(sorted(mean)[1:-1]),
        "p50_saving_median_ms": statistics.median(p50),
        "p95_saving_median_ms": statistics.median(p95),
        "wins": sum(x > 0 for x in mean),
    }


def phase_values(path, expected_micro, expected_alloc):
    pattern = re.compile(r"tile_n=92 micro_pack=(\d) alloc_preserve=(\d).*input_ns=(\d+) gemm_output_ns=(\d+)")
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        m = pattern.search(line)
        if m and int(m.group(1)) == expected_micro and int(m.group(2)) == expected_alloc:
            rows.append((int(m.group(3)) / 1e6, int(m.group(4)) / 1e6))
    if len(rows) != 110:
        raise SystemExit("expected 110 phase samples in %s, got %d" % (path, len(rows)))
    measured = rows[10:]
    return {
        "samples": len(measured),
        "input_median_ms": statistics.median(x[0] for x in measured),
        "gemm_output_median_ms": statistics.median(x[1] for x in measured),
        "total_median_ms": statistics.median(x[0] + x[1] for x in measured),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)

    blocks = []
    for directory in sorted((out / "raw").glob("block*")):
        rows = {}
        for path in directory.glob("seq*_*.json"):
            route = path.stem.split("_")[-1]
            rows[route] = json.loads(path.read_text())
        if set(rows) != set(ROUTES):
            continue
        if any(float(x["mean_ms"]) / float(x["p50_ms"]) > 1.10 for x in rows.values()):
            continue
        blocks.append(rows)
    if len(blocks) != 5:
        raise SystemExit("expected five valid blocks, got %d" % len(blocks))

    route_summary = {}
    for route in ROUTES:
        means = [float(b[route]["mean_ms"]) for b in blocks]
        route_summary[route] = {
            "mean_of_block_means_ms": statistics.mean(means),
            "median_of_block_means_ms": statistics.median(means),
            "cv_percent": cv_percent(means),
        }
    comparisons = {
        "parent_vs_c0": delta(blocks, "parent", "c0"),
        "c0_vs_c1": delta(blocks, "c0", "c1"),
        "c1_vs_c3": delta(blocks, "c1", "c3"),
        "parent_vs_c3": delta(blocks, "parent", "c3"),
    }
    phase_c1 = phase_values(out / "phase" / "c1.stderr.log", 0, 0)
    phase_c3 = phase_values(out / "phase" / "c3.stderr.log", 1, 1)
    phase = {
        "c1": phase_c1,
        "c3": phase_c3,
        "input_median_saving_ms": phase_c1["input_median_ms"] - phase_c3["input_median_ms"],
        "gemm_output_median_delta_ms": phase_c1["gemm_output_median_ms"] - phase_c3["gemm_output_median_ms"],
    }
    pc0 = comparisons["parent_vs_c0"]
    c13 = comparisons["c1_vs_c3"]
    pc3 = comparisons["parent_vs_c3"]
    gates = {
        "correctness_pass": (out / "correctness" / "PASS.txt").exists(),
        "parent_vs_c0_abs_median_delta_le_0p15": abs(pc0["mean_saving_median_ms"]) <= 0.15,
        "c3_vs_c1_median_saving_ge_0p05": c13["mean_saving_median_ms"] >= 0.05,
        "c3_vs_c1_trimmed_saving_ge_0p05": c13["mean_saving_20pct_trimmed_ms"] >= 0.05,
        "c3_vs_c1_wins_ge_4_of_5": c13["wins"] >= 4,
        "c3_vs_c1_p95_median_nonnegative": c13["p95_saving_median_ms"] >= 0.0,
        "c3_vs_parent_median_saving_ge_0p15": pc3["mean_saving_median_ms"] >= 0.15,
        "c3_vs_parent_trimmed_saving_ge_0p15": pc3["mean_saving_20pct_trimmed_ms"] >= 0.15,
        "c3_vs_parent_wins_ge_4_of_5": pc3["wins"] >= 4,
        "c3_vs_parent_p95_median_nonnegative": pc3["p95_saving_median_ms"] >= 0.0,
        "all_route_cv_le_1p5": all(x["cv_percent"] <= 1.5 for x in route_summary.values()),
        "phase_input_median_saving_ge_0p03": phase["input_median_saving_ms"] >= 0.03,
    }
    decision = "SELECT_ALLOC_PRESERVED_MICROPACK12_FOR_FORMAL" if all(gates.values()) else "DROP_ALLOC_PRESERVED_MICROPACK12_SCREEN"
    report = {
        "experiment_id": "HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-DEV-R1",
        "status": "PASS",
        "decision": decision,
        "valid_blocks": len(blocks),
        "route_summary": route_summary,
        "comparisons": comparisons,
        "phase": phase,
        "workspace_model": {
            "c1_and_c3_allocated_scratch_per_worker_bytes": 188416,
            "c1_actively_touched_scratch_per_worker_bytes": 188416,
            "c3_actively_touched_scratch_per_worker_bytes": 24576,
            "active_scratch_reduction_bytes_per_worker": 163840,
            "active_scratch_reduction_percent": 86.95652173913044,
            "allocation_size_and_lifetime_preserved": true
        },
        "gates": gates,
        "claim_policy": "development-only; SELECT requires a separate formal gate"
    }
    (out / "HC-CV51-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-SCREEN-R1.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "decision.txt").write_text(decision + "\n")
    print(decision)


if __name__ == "__main__":
    main()
