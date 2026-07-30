#!/usr/bin/env python3
"""Analyze HC-CV52 three-arm fixed100 formal gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


VARIANTS = ("parent", "c0", "candidate")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def describe(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": len(values), "mean": mean, "median": statistics.median(values),
        "p95": percentile(values, 0.95), "min": min(values), "max": max(values),
        "std": std, "cv_percent": 100.0 * std / abs(mean) if mean else 0.0,
    }


def trimmed_mean(values: list[float]) -> float:
    ordered = sorted(values)
    trim = int(len(ordered) * 0.20)
    core = ordered[trim:len(ordered) - trim] if trim else ordered
    return statistics.fmean(core)


def comparison(rows: list[dict], control: str, candidate: str) -> dict:
    mean = [row[control]["mean_ms"] - row[candidate]["mean_ms"] for row in rows]
    p50 = [row[control]["p50_ms"] - row[candidate]["p50_ms"] for row in rows]
    p95 = [row[control]["p95_ms"] - row[candidate]["p95_ms"] for row in rows]
    result = {
        "control": control,
        "candidate": candidate,
        "paired_mean_saving_ms": describe(mean),
        "paired_p50_saving_ms": describe(p50),
        "paired_p95_saving_ms": describe(p95),
        "positive_mean_wins": sum(value > 0 for value in mean),
    }
    result["paired_mean_saving_ms"]["trimmed_mean"] = trimmed_mean(mean)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir
    index = list(csv.DictReader((out / "attempt_index.csv").open(encoding="utf-8")))
    valid = [entry for entry in index if entry["status"] == "VALID"]
    rows = []
    for entry in valid:
        attempt = int(entry["attempt"])
        restart = int(entry["valid_restart"])
        directory = out / "raw" / f"attempt{attempt:02d}"
        data = {}
        for sequence, variant in enumerate(entry["order"].split("-"), 1):
            payload = json.loads((directory / f"seq{sequence}_{variant}.json").read_text(encoding="utf-8"))
            data[variant] = {key: float(payload[key]) for key in ("mean_ms", "p50_ms", "p95_ms", "max_ms")}
        if set(data) != set(VARIANTS):
            raise SystemExit(f"attempt {attempt} variants mismatch: {sorted(data)}")
        rows.append({"restart": restart, "attempt": attempt, "order": entry["order"], **data})

    runtime = {
        variant: {metric: describe([row[variant][metric] for row in rows]) for metric in ("mean_ms", "p50_ms", "p95_ms")}
        for variant in VARIANTS
    } if rows else {}
    p_c0 = comparison(rows, "parent", "c0") if rows else {}
    p_c1 = comparison(rows, "parent", "candidate") if rows else {}
    c0_c1 = comparison(rows, "c0", "candidate") if rows else {}

    gates = {
        "screen_selected_alloc_preserved_micropack12": (out / "screen_decision.txt").read_text(encoding="utf-8").strip() == "SELECT_ALLOC_PRESERVED_MICROPACK12_FOR_FORMAL",
        "inherited_correctness_and_audits": all((out / name).is_file() for name in (
            "correctness/inherited_PASS.txt", "trace/PASS.txt", "disassembly/PASS.txt")),
        "fresh_fixed100_byte_identical": (out / "correctness" / "formal_fixed100_PASS.txt").is_file(),
        "nine_valid_restarts": len(rows) == 9,
        "parent_vs_c0_abs_median_delta_le_0_15ms": bool(rows) and abs(p_c0["paired_mean_saving_ms"]["median"]) <= 0.15,
        "candidate_vs_parent_median_saving_ge_0_15ms": bool(rows) and p_c1["paired_mean_saving_ms"]["median"] >= 0.15,
        "candidate_vs_parent_trimmed_saving_ge_0_15ms": bool(rows) and p_c1["paired_mean_saving_ms"]["trimmed_mean"] >= 0.15,
        "candidate_vs_parent_wins_ge_8_of_9": bool(rows) and p_c1["positive_mean_wins"] >= 8,
        "candidate_vs_parent_p95_median_nonnegative": bool(rows) and p_c1["paired_p95_saving_ms"]["median"] >= 0.0,
        "candidate_vs_c0_median_saving_ge_0_15ms": bool(rows) and c0_c1["paired_mean_saving_ms"]["median"] >= 0.15,
        "candidate_vs_c0_trimmed_saving_ge_0_15ms": bool(rows) and c0_c1["paired_mean_saving_ms"]["trimmed_mean"] >= 0.15,
        "candidate_vs_c0_wins_ge_8_of_9": bool(rows) and c0_c1["positive_mean_wins"] >= 8,
        "candidate_vs_c0_p95_median_nonnegative": bool(rows) and c0_c1["paired_p95_saving_ms"]["median"] >= 0.0,
        "all_route_cv_le_1_5pct": bool(rows) and all(runtime[v]["mean_ms"]["cv_percent"] <= 1.5 for v in VARIANTS),
    }
    if len(rows) != 9:
        decision = "INVALID_INSUFFICIENT_VALID_BLOCKS"
    else:
        decision = "KEEP_CONV4_W63_MICROPACK12_ALLOC_FIXED100" if all(gates.values()) else "DROP_CONV4_W63_MICROPACK12_ALLOC_FIXED100"

    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV52-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-FORMAL-R1",
        "parent_id": "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3",
        "decision": decision,
        "selected": {"algorithm": "Winograd F63", "TILE_N": 92, "tasks": 8, "micro_pack_n": 12, "allocation_preserved": True},
        "attempts_total": len(index),
        "invalid_whole_blocks": sum(entry["status"] != "VALID" for entry in index),
        "runtime": runtime,
        "comparisons": {"parent_vs_c0": p_c0, "parent_vs_candidate": p_c1, "c0_vs_candidate": c0_c1},
        "gates": gates,
        "blocks": rows,
    }
    (out / "HC-CV52-CONV4-W63-MICROPACK12-ALLOC-FIXED100-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        with (out / "HC-CV52-CONV4-W63-MICROPACK12-ALLOC-FIXED100-PAIRED-R1.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["restart", "attempt", "order", "route", "mean_ms", "p50_ms", "p95_ms", "max_ms"])
            for row in rows:
                for variant in VARIANTS:
                    writer.writerow([row["restart"], row["attempt"], row["order"], variant,
                                     row[variant]["mean_ms"], row[variant]["p50_ms"],
                                     row[variant]["p95_ms"], row[variant]["max_ms"]])

    lines = [
        "# HC-CV52 conv4 Winograd-F63 allocation-preserved micro-pack12 formal R1", "",
        f"- Decision: `{decision}`",
        "- Frozen candidate: `TILE_N=92`, 8 N-axis tasks, micro-pack N=12, original scratch allocation preserved",
        f"- Valid restarts: `{len(rows)}/9`",
        f"- Invalid whole blocks retained: `{report['invalid_whole_blocks']}`", "",
    ]
    if rows:
        lines += [
            "| Comparison | Median mean save | 20% trimmed save | Wins | Median P95 save |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, item in (("P->C0", p_c0), ("P->candidate", p_c1), ("C0->candidate", c0_c1)):
            lines.append("| %s | %.6f ms | %.6f ms | %d/9 | %.6f ms |" % (
                label, item["paired_mean_saving_ms"]["median"], item["paired_mean_saving_ms"]["trimmed_mean"],
                item["positive_mean_wins"], item["paired_p95_saving_ms"]["median"],
            ))
        lines += ["", "## Gates", "", "| Gate | Result |", "|---|:---:|"]
        lines += [f"| {key} | {'PASS' if value else 'FAIL'} |" for key, value in gates.items()]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "decision.txt").write_text(decision + "\n", encoding="utf-8")
    print(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
