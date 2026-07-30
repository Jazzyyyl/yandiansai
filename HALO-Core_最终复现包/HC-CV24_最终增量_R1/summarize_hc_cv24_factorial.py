#!/usr/bin/env python3
"""Summarize HC-CV24 2^3 same-binary factorial attribution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


VARIANTS = [f"a{a}_b{b}_c{c}" for a in (0, 1) for b in (0, 1) for c in (0, 1)]
BASELINE = "a0_b0_c0"
RESTARTS = 5
CYCLIC_STEP = 3
CONTRASTS = ["A", "B", "C", "AB", "AC", "BC", "ABC"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values)
    return {
        "count": len(values),
        "mean_ms": mean,
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "stdev_ms": stdev,
        "cv_percent": stdev / mean * 100.0,
    }


def levels(variant: str) -> dict[str, int]:
    parts = variant.split("_")
    return {part[0].upper(): int(part[1]) for part in parts}


def sign_for(variant: str, contrast: str) -> int:
    value = 1
    variant_levels = levels(variant)
    for factor in contrast:
        value *= 1 if variant_levels[factor] else -1
    return value


def trimmed_mean(values: list[float]) -> float:
    return statistics.fmean(sorted(values)[1:-1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--correctness-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tile", type=int, required=True)
    parser.add_argument("--unroll", type=int, required=True)
    args = parser.parse_args()

    orders: list[list[str]] = []
    rows: list[dict[str, object]] = []
    for restart in range(1, RESTARTS + 1):
        shift = ((restart - 1) * CYCLIC_STEP) % len(VARIANTS)
        order = VARIANTS[shift:] + VARIANTS[:shift]
        orders.append(order)
        for sequence, variant in enumerate(order, start=1):
            path = args.raw_dir / f"rep{restart}_{sequence}_{variant}.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("output") != "out0":
                raise ValueError(f"invalid benchmark output for {path}: {raw.get('output')}")
            rows.append(
                {
                    "restart": restart,
                    "sequence": sequence,
                    "variant": variant,
                    "A": levels(variant)["A"],
                    "B": levels(variant)["B"],
                    "C": levels(variant)["C"],
                    "mean_ms": float(raw["mean_ms"]),
                    "p50_ms": float(raw["p50_ms"]),
                    "p95_ms": float(raw["p95_ms"]),
                    "raw_sha256": sha256(path),
                }
            )

    summaries = {
        variant: aggregate([float(row["mean_ms"]) for row in rows if row["variant"] == variant])
        for variant in VARIANTS
    }
    reference = args.correctness_dir / f"{BASELINE}.bin"
    correctness = {
        variant: {
            "byte_identical_to_000": reference.read_bytes()
            == (args.correctness_dir / f"{variant}.bin").read_bytes(),
            "sha256": sha256(args.correctness_dir / f"{variant}.bin"),
        }
        for variant in VARIANTS
    }

    comparisons: dict[str, object] = {}
    decisions: dict[str, object] = {}
    for variant in VARIANTS:
        if variant == BASELINE:
            decisions[variant] = {"decision": "BASELINE", "checks": {"byte_identical": True}}
            continue
        pairs = []
        for restart in range(1, RESTARTS + 1):
            baseline_row = next(
                row for row in rows if row["restart"] == restart and row["variant"] == BASELINE
            )
            candidate_row = next(
                row for row in rows if row["restart"] == restart and row["variant"] == variant
            )
            saving = float(baseline_row["mean_ms"]) - float(candidate_row["mean_ms"])
            pairs.append(
                {
                    "restart": restart,
                    "baseline_ms": baseline_row["mean_ms"],
                    "candidate_ms": candidate_row["mean_ms"],
                    "save_ms": saving,
                    "win": saving > 0,
                }
            )
        savings = [float(pair["save_ms"]) for pair in pairs]
        comparison = {
            "pairs": pairs,
            "wins": sum(bool(pair["win"]) for pair in pairs),
            "mean_save_ms": statistics.fmean(savings),
            "median_save_ms": statistics.median(savings),
            "trimmed_mean_save_ms": trimmed_mean(savings),
        }
        comparisons[variant] = comparison
        checks = {
            "byte_identical": correctness[variant]["byte_identical_to_000"],
            "baseline_cv_le_2_percent": summaries[BASELINE]["cv_percent"] <= 2.0,
            "candidate_cv_le_2_percent": summaries[variant]["cv_percent"] <= 2.0,
            "median_save_ge_0_10_ms": comparison["median_save_ms"] >= 0.10,
            "trimmed_mean_save_ge_0_10_ms": comparison["trimmed_mean_save_ms"] >= 0.10,
            "wins_ge_4_of_5": comparison["wins"] >= 4,
        }
        decisions[variant] = {
            "decision": "ELIGIBLE_FINALIST" if all(checks.values()) else "NOT_FINALIST",
            "checks": checks,
        }

    eligible = [
        variant
        for variant in VARIANTS
        if variant != BASELINE and decisions[variant]["decision"] == "ELIGIBLE_FINALIST"
    ]
    selected = max(
        eligible,
        key=lambda variant: float(comparisons[variant]["trimmed_mean_save_ms"]),
        default=BASELINE,
    )

    effects: dict[str, object] = {}
    for contrast in CONTRASTS:
        restart_effects = []
        for restart in range(1, RESTARTS + 1):
            restart_rows = [row for row in rows if row["restart"] == restart]
            positive = statistics.fmean(
                float(row["mean_ms"]) for row in restart_rows if sign_for(str(row["variant"]), contrast) > 0
            )
            negative = statistics.fmean(
                float(row["mean_ms"]) for row in restart_rows if sign_for(str(row["variant"]), contrast) < 0
            )
            restart_effects.append(positive - negative)
        effects[contrast] = {
            "definition": "mean latency at positive contrast minus mean latency at negative contrast",
            "restart_latency_effect_ms": restart_effects,
            "latency_effect_ms": statistics.fmean(restart_effects),
            "saving_effect_ms": -statistics.fmean(restart_effects),
            "median_latency_effect_ms": statistics.median(restart_effects),
        }

    cell_mean = {variant: float(summaries[variant]["mean_ms"]) for variant in VARIANTS}
    conditional_savings = {
        "A_given_B1_C1_ms": cell_mean["a0_b1_c1"] - cell_mean["a1_b1_c1"],
        "B_given_A1_C1_ms": cell_mean["a1_b0_c1"] - cell_mean["a1_b1_c1"],
        "C_given_A1_B1_ms": cell_mean["a1_b1_c0"] - cell_mean["a1_b1_c1"],
    }
    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV24-FACTORIAL-R1",
        "status": "PASS",
        "protocol": {
            "design": "2^3 full factorial",
            "fixed_tensors": 100,
            "independent_restarts": RESTARTS,
            "cyclic_step": CYCLIC_STEP,
            "orders": orders,
            "threads": 8,
            "affinity": "0-7",
            "warmup": 10,
            "same_candidate_binary": True,
            "selection_gate_ms": 0.10,
        },
        "factors": {
            "A": "HC-CV18 exact dequantize + SiLU",
            "B": "HC-CV19 high/low exact SiLU epilogue",
            "C": "HC-CV18-A cat10 segmented exact quantization",
        },
        "hc_cv23_selection": {"spatial_tile": args.tile, "pixel_unroll": args.unroll},
        "baseline_variant": BASELINE,
        "summaries": summaries,
        "correctness": correctness,
        "comparisons_vs_000": comparisons,
        "decisions": decisions,
        "factorial_effects": effects,
        "conditional_savings_at_full_stack": conditional_savings,
        "eligible_finalists": eligible,
        "selected_variant": selected,
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "HC-CV24-SUMMARY-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (args.out_dir / "HC-CV24-RAW-R1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir / "HC-CV24-PAIRED-R1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["variant", "restart", "baseline_ms", "candidate_ms", "save_ms", "win"],
        )
        writer.writeheader()
        for variant, comparison in comparisons.items():
            for pair in comparison["pairs"]:
                writer.writerow({"variant": variant, **pair})
    with (args.out_dir / "HC-CV24-EFFECTS-R1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["contrast", "latency_effect_ms", "saving_effect_ms", "median_latency_effect_ms"],
        )
        writer.writeheader()
        for contrast, effect in effects.items():
            writer.writerow(
                {
                    "contrast": contrast,
                    "latency_effect_ms": effect["latency_effect_ms"],
                    "saving_effect_ms": effect["saving_effect_ms"],
                    "median_latency_effect_ms": effect["median_latency_effect_ms"],
                }
            )

    lines = [
        "# HC-CV24 三因子全组合归因 R1",
        "",
        f"- selected_variant: `{selected}`",
        f"- HC-CV23 tile/unroll: `{args.tile}/{args.unroll}`",
        "- 负的 latency effect / 正的 saving effect 表示有利。",
        "",
        "| Variant | Mean ms | CV | Median save vs 000 | Wins | Decision |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for variant in VARIANTS:
        if variant == BASELINE:
            lines.append(
                f"| {variant} | {summaries[variant]['mean_ms']:.6f} | "
                f"{summaries[variant]['cv_percent']:.3f}% | — | — | BASELINE |"
            )
        else:
            comp = comparisons[variant]
            lines.append(
                f"| {variant} | {summaries[variant]['mean_ms']:.6f} | "
                f"{summaries[variant]['cv_percent']:.3f}% | {comp['median_save_ms']:.6f} | "
                f"{comp['wins']}/5 | {decisions[variant]['decision']} |"
            )
    lines.extend(
        [
            "",
            "| Contrast | Latency effect ms | Saving effect ms |",
            "|---|---:|---:|",
            *[
                f"| {name} | {effects[name]['latency_effect_ms']:.6f} | "
                f"{effects[name]['saving_effect_ms']:.6f} |"
                for name in CONTRASTS
            ],
        ]
    )
    (args.out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"selected_variant": selected, "eligible": eligible}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
