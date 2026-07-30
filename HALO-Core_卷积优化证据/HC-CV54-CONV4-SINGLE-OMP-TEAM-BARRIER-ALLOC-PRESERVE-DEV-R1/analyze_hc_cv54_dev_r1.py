#!/usr/bin/env python3
import argparse
import json
import math
import pathlib
import re
import statistics


ROUTES = ("c3", "hc54")


def p95(values):
    xs = sorted(values)
    return xs[math.ceil(0.95 * len(xs)) - 1]


def cv_percent(values):
    return statistics.pstdev(values) / statistics.mean(values) * 100.0


def phase_values(path, expected_single_team):
    pattern = re.compile(
        r"tile_n=92 micro_pack=1 alloc_preserve=1 single_team=(\d).*input_ns=(\d+) gemm_output_ns=(\d+)"
    )
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        match = pattern.search(line)
        if match and int(match.group(1)) == expected_single_team:
            rows.append((int(match.group(2)) / 1e6, int(match.group(3)) / 1e6))
    if len(rows) != 110:
        raise SystemExit(f"expected 110 phase rows in {path}, got {len(rows)}")
    rows = rows[10:]
    totals = [a + b for a, b in rows]
    return {
        "samples": len(rows),
        "input_median_ms": statistics.median(a for a, _ in rows),
        "gemm_output_median_ms": statistics.median(b for _, b in rows),
        "total_median_ms": statistics.median(totals),
        "total_p95_ms": p95(totals),
    }


def delta(blocks):
    mean = [float(b["c3"]["mean_ms"]) - float(b["hc54"]["mean_ms"]) for b in blocks]
    p50 = [float(b["c3"]["p50_ms"]) - float(b["hc54"]["p50_ms"]) for b in blocks]
    p95s = [float(b["c3"]["p95_ms"]) - float(b["hc54"]["p95_ms"]) for b in blocks]
    return {
        "definition": "c3 minus hc54; positive means hc54 is faster",
        "mean_savings_ms": mean,
        "mean_saving_median_ms": statistics.median(mean),
        "mean_saving_20pct_trimmed_ms": statistics.mean(sorted(mean)[1:-1]),
        "p50_saving_median_ms": statistics.median(p50),
        "p95_savings_ms": p95s,
        "p95_saving_median_ms": statistics.median(p95s),
        "wins": sum(value > 0 for value in mean),
    }


def trace_audit(path):
    text = pathlib.Path(path).read_text()
    events = re.findall(r"HC_CV54_ALLOC event=(\w+) bytes=(\d+)", text)
    expected = [
        ("bt_live", "1507328"),
        ("b_micro_create", "1507328"),
        ("b_micro_release", "1507328"),
        ("top_tile_create", "753664"),
    ]
    mapping = re.search(r"HC_CV54_TASK_MAP input=([0-9,]+) output=([0-9,]+)", text)
    if not mapping:
        return {"events": events, "events_exact": events == expected, "mapping_present": False}
    inputs = [int(x) for x in mapping.group(1).split(",")]
    outputs = [int(x) for x in mapping.group(2).split(",")]
    return {
        "events": events,
        "expected_events": expected,
        "events_exact": events == expected,
        "mapping_present": True,
        "input_owner": inputs,
        "output_owner": outputs,
        "same_iteration_owner": inputs == outputs,
        "all_eight_threads_used": sorted(set(inputs)) == list(range(8)) and sorted(set(outputs)) == list(range(8)),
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
        if any(float(row["mean_ms"]) / float(row["p50_ms"]) > 1.10 for row in rows.values()):
            continue
        blocks.append(rows)
    if len(blocks) != 5:
        raise SystemExit(f"expected five valid blocks, got {len(blocks)}")

    route_summary = {}
    for route in ROUTES:
        means = [float(block[route]["mean_ms"]) for block in blocks]
        route_summary[route] = {
            "mean_of_block_means_ms": statistics.mean(means),
            "median_of_block_means_ms": statistics.median(means),
            "cv_percent": cv_percent(means),
        }

    comparison = delta(blocks)
    phase_c3 = phase_values(out / "phase" / "c3.stderr.log", 0)
    phase_hc54 = phase_values(out / "phase" / "hc54.stderr.log", 1)
    phase = {
        "c3": phase_c3,
        "hc54": phase_hc54,
        "input_median_saving_ms": phase_c3["input_median_ms"] - phase_hc54["input_median_ms"],
        "gemm_output_median_saving_ms": phase_c3["gemm_output_median_ms"] - phase_hc54["gemm_output_median_ms"],
        "total_median_saving_ms": phase_c3["total_median_ms"] - phase_hc54["total_median_ms"],
        "total_p95_saving_ms": phase_c3["total_p95_ms"] - phase_hc54["total_p95_ms"],
    }
    trace = trace_audit(out / "trace" / "hc54.stderr.log")
    source_audit = json.loads((out / "source_audit.json").read_text())
    gates = {
        "correctness_pass": (out / "correctness" / "PASS.txt").exists(),
        "source_audit_all_true": all(source_audit.values()),
        "allocation_events_exact": trace.get("events_exact", False),
        "task_mapping_present": trace.get("mapping_present", False),
        "same_iteration_owner": trace.get("same_iteration_owner", False),
        "all_eight_threads_used": trace.get("all_eight_threads_used", False),
        "mean_median_saving_ge_0p08": comparison["mean_saving_median_ms"] >= 0.08,
        "mean_trimmed_saving_ge_0p08": comparison["mean_saving_20pct_trimmed_ms"] >= 0.08,
        "wins_ge_4_of_5": comparison["wins"] >= 4,
        "whole_network_p95_median_nonnegative": comparison["p95_saving_median_ms"] >= 0.0,
        "local_total_p95_saving_ge_0p05": phase["total_p95_saving_ms"] >= 0.05,
        "route_cv_le_1p5": all(value["cv_percent"] <= 1.5 for value in route_summary.values()),
    }
    decision = "SELECT_HC54_FOR_SLOVENSKA600" if all(gates.values()) else "DROP_HC54_SINGLE_TEAM_DEV"
    report = {
        "experiment_id": "HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1",
        "status": "PASS",
        "decision": decision,
        "valid_blocks": len(blocks),
        "route_summary": route_summary,
        "comparison": comparison,
        "phase": phase,
        "trace_audit": trace,
        "source_audit": source_audit,
        "gates": gates,
        "claim_policy": "development only; SELECT requires Slovenska600, fixed9 and full-video gates",
    }
    (out / "HC-CV54-DEV-SUMMARY-R1.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "decision.txt").write_text(decision + "\n")
    print(decision)


if __name__ == "__main__":
    main()
