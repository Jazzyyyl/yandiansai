#!/usr/bin/env python3
import argparse
import json
import pathlib
import statistics


ROUTES = ("t0u", "t0b", "t92u", "t92b")


def cv_percent(xs):
    return statistics.pstdev(xs) / statistics.mean(xs) * 100.0


def summarize_delta(blocks, left, right):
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
    effects = {
        "tile_unbound_t0u_vs_t92u": summarize_delta(blocks, "t0u", "t92u"),
        "tile_bound_t0b_vs_t92b": summarize_delta(blocks, "t0b", "t92b"),
        "bind_at_t0_t0u_vs_t0b": summarize_delta(blocks, "t0u", "t0b"),
        "bind_at_t92_t92u_vs_t92b": summarize_delta(blocks, "t92u", "t92b"),
    }
    tile_bound = effects["tile_bound_t0b_vs_t92b"]
    bind_t92 = effects["bind_at_t92_t92u_vs_t92b"]
    bind_t0 = effects["bind_at_t0_t0u_vs_t0b"]
    gates = {
        "t92b_vs_t0b_median_saving_ge_0p15": tile_bound["mean_saving_median_ms"] >= 0.15,
        "t92b_vs_t0b_wins_ge_4_of_5": tile_bound["wins"] >= 4,
        "t92b_vs_t0b_p95_median_nonnegative": tile_bound["p95_saving_median_ms"] >= 0.0,
        "t92_binding_mean_median_ge_minus_0p05": bind_t92["mean_saving_median_ms"] >= -0.05,
        "t92_binding_p95_median_nonnegative": bind_t92["p95_saving_median_ms"] >= 0.0,
        "t0_binding_abs_median_delta_le_0p15": abs(bind_t0["mean_saving_median_ms"]) <= 0.15,
        "all_route_cv_le_1p5": all(x["cv_percent"] <= 1.5 for x in route_summary.values()),
    }
    decision = "SELECT_BOUND_T92_FOR_PARENT_FORMAL" if all(gates.values()) else "DROP_TOPOLOGY_BIND_RECOVERY"
    report = {
        "experiment_id": "HC-CV49-CONV4-W63-TOPOLOGY-BIND-FACTORIAL-R1",
        "status": "PASS",
        "decision": decision,
        "valid_blocks": len(blocks),
        "route_summary": route_summary,
        "effects": effects,
        "gates": gates,
        "claim_policy": "development-only; no deployment speed claim"
    }
    (out / "HC-CV49-CONV4-W63-TOPOLOGY-BIND-FACTORIAL-R1.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "decision.txt").write_text(decision + "\n")
    print(decision)


if __name__ == "__main__":
    main()
