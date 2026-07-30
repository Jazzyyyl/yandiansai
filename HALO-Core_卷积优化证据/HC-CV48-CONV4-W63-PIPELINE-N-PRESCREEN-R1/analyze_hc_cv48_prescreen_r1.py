#!/usr/bin/env python3
import argparse
import json
import pathlib
import statistics


def cv_percent(values):
    return statistics.pstdev(values) / statistics.mean(values) * 100.0


def trimmed_mean(values):
    ordered = sorted(values)
    return statistics.mean(ordered[1:-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = pathlib.Path(args.out_dir)

    pairs = []
    for pair_dir in sorted((out / "raw").glob("pair*")):
        paths = list(pair_dir.glob("*.json"))
        rows = {p.stem.split("_")[-1]: json.loads(p.read_text()) for p in paths}
        if set(rows) != {"c1", "c2"}:
            continue
        if any(float(x["mean_ms"]) / float(x["p50_ms"]) > 1.10 for x in rows.values()):
            continue
        pairs.append({
            "pair": pair_dir.name,
            "c1": rows["c1"],
            "c2": rows["c2"],
            "mean_saving_ms": float(rows["c1"]["mean_ms"]) - float(rows["c2"]["mean_ms"]),
            "p50_saving_ms": float(rows["c1"]["p50_ms"]) - float(rows["c2"]["p50_ms"]),
            "p95_saving_ms": float(rows["c1"]["p95_ms"]) - float(rows["c2"]["p95_ms"]),
        })

    if len(pairs) != 5:
        raise SystemExit("expected 5 valid pairs, got %d" % len(pairs))

    mean_savings = [x["mean_saving_ms"] for x in pairs]
    p50_savings = [x["p50_saving_ms"] for x in pairs]
    p95_savings = [x["p95_saving_ms"] for x in pairs]
    c1_means = [float(x["c1"]["mean_ms"]) for x in pairs]
    c2_means = [float(x["c2"]["mean_ms"]) for x in pairs]
    gates = {
        "mean_saving_median_ge_0p05": statistics.median(mean_savings) >= 0.05,
        "mean_saving_trimmed_ge_0p05": trimmed_mean(mean_savings) >= 0.05,
        "wins_ge_4_of_5": sum(x > 0 for x in mean_savings) >= 4,
        "p95_saving_median_nonnegative": statistics.median(p95_savings) >= 0.0,
        "c1_cv_le_1p5_percent": cv_percent(c1_means) <= 1.5,
        "c2_cv_le_1p5_percent": cv_percent(c2_means) <= 1.5,
    }
    decision = "SELECT_PIPELINE_N_FOR_FORMAL" if all(gates.values()) else "DROP_PIPELINE_N_PRESCREEN"
    report = {
        "experiment_id": "HC-CV48-CONV4-W63-PIPELINE-N-PRESCREEN-R1",
        "status_class": "EXPLORATORY_PRESCREEN",
        "decision": decision,
        "valid_pairs": len(pairs),
        "pairs": pairs,
        "summary": {
            "c1_mean_of_restart_means_ms": statistics.mean(c1_means),
            "c2_mean_of_restart_means_ms": statistics.mean(c2_means),
            "mean_saving_median_ms": statistics.median(mean_savings),
            "mean_saving_20pct_trimmed_ms": trimmed_mean(mean_savings),
            "p50_saving_median_ms": statistics.median(p50_savings),
            "p95_saving_median_ms": statistics.median(p95_savings),
            "wins": sum(x > 0 for x in mean_savings),
            "c1_cv_percent": cv_percent(c1_means),
            "c2_cv_percent": cv_percent(c2_means),
        },
        "gates": gates,
        "claim_policy": "elimination-only; never a deployable speed claim"
    }
    (out / "HC-CV48-CONV4-W63-PIPELINE-N-PRESCREEN-R1.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (out / "decision.txt").write_text(decision + "\n")
    print(decision)


if __name__ == "__main__":
    main()
