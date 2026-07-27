#!/usr/bin/env python3
"""Summarize official AOR vector math against NCNN neon_mathfun."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def speedup(base: float | None, other: float | None) -> float | None:
    if not base or not other:
        return None
    return base / other


def index_rows(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in data.get("benchmarks", [])}


def enrich(data: dict[str, Any]) -> list[dict[str, Any]]:
    by_name = index_rows(data)
    rows: list[dict[str, Any]] = []
    for row in data.get("benchmarks", []):
        enriched = dict(row)
        baseline_name = row.get("baseline")
        baseline = by_name.get(baseline_name or "")
        if baseline and baseline.get("available"):
            enriched["speedup_vs_baseline"] = speedup(baseline.get("mean_ms"), row.get("mean_ms"))
        else:
            enriched["speedup_vs_baseline"] = None
        rows.append(enriched)
    return rows


def decision(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    by_name = {row["name"]: row for row in rows}
    notes: list[str] = []
    if not any(row.get("available") for row in rows if row["name"].startswith("official_aor_")):
        return "blocked_no_official_aor_mathlib", ["Official AOR mathlib was not linked; build it before promotion."]

    swish = by_name.get("official_aor_swish", {})
    exp_neg = by_name.get("official_aor_expf_neg", {})
    dfl12 = by_name.get("official_aor_dfl12", {})
    softmax12 = by_name.get("official_aor_softmax12", {})

    swish_su = swish.get("speedup_vs_baseline")
    exp_su = exp_neg.get("speedup_vs_baseline")
    dfl_su = dfl12.get("speedup_vs_baseline")
    sm_su = softmax12.get("speedup_vs_baseline")

    if exp_su is not None:
        notes.append(f"official_aor_expf_neg vs ncnn_exp_ps_neg: {exp_su:.4f}x")
    if swish_su is not None:
        notes.append(f"official_aor_swish vs ncnn_swish_sigmoid_ps: {swish_su:.4f}x")
    if sm_su is not None:
        notes.append(f"official_aor_softmax12 vs ncnn_softmax12: {sm_su:.4f}x")
    if dfl_su is not None:
        notes.append(f"official_aor_dfl12 vs ncnn_dfl12: {dfl_su:.4f}x")

    swish_err = swish.get("max_abs_error", 0.0) or 0.0
    exp_err = exp_neg.get("max_abs_error", 0.0) or 0.0
    dfl_err = dfl12.get("max_abs_error", 0.0) or 0.0

    if swish_su and swish_su >= 1.15 and swish_err <= 1e-4:
        return "promote_silu_patch_candidate", notes
    if exp_su and exp_su >= 1.15 and dfl_su and dfl_su >= 1.05 and exp_err <= 1e-5 and dfl_err <= 1e-4:
        return "promote_tail_math_candidate", notes
    if any((v or 0) >= 1.05 for v in [exp_su, swish_su, dfl_su, sm_su]):
        return "hold_microbench_positive_needs_e2e_gate", notes
    return "hold_official_aor_not_faster_than_ncnn_mathfun", notes


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family",
        "name",
        "baseline",
        "available",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "speedup_vs_baseline",
        "max_abs_error",
        "mean_abs_error",
        "rms_abs_error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def write_md(data: dict[str, Any], rows: list[dict[str, Any]], path: Path, decision_name: str, notes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = data.get("config", {})
    lines = [
        "# AOR vs NCNN Fast-Math Microbench",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
    ]
    for key in ["n", "rows", "softmax80_rows", "warmup", "runs", "has_neon", "has_official_aor"]:
        lines.append(f"| {key} | {config.get(key, '-')} |")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| Family | Benchmark | Baseline | Mean ms | p95 ms | Speedup | Max abs error |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if not row.get("available"):
            lines.append(f"| {row.get('family')} | `{row.get('name')}` | `{row.get('baseline')}` | unavailable | - | - | - |")
            continue
        lines.append(
            f"| {row.get('family')} | `{row.get('name')}` | `{row.get('baseline')}` | "
            f"{fmt(row.get('mean_ms'))} | {fmt(row.get('p95_ms'))} | {fmt(row.get('speedup_vs_baseline'), 4)}x | "
            f"{fmt(row.get('max_abs_error'), 8)} |"
        )
    lines.extend(["", "## Gate Decision", "", f"- Decision: `{decision_name}`."])
    for note in notes:
        lines.append(f"- {note}.")
    lines.extend(
        [
            "- Promotion to NCNN source patch requires official AOR to beat NCNN neon_mathfun on the same distribution, then pass tensor/video E2E and COCO gates.",
            "- This report compares against NCNN vector math, not scalar libm; that is the relevant bar for a whole-inference fast-math upgrade.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    raw = json.loads(Path(args.json).read_text(encoding="utf-8"))
    rows = enrich(raw)
    decision_name, notes = decision(rows)
    out = {"config": raw.get("config", {}), "decision": decision_name, "notes": notes, "benchmarks": rows}
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(rows, Path(args.csv))
    write_md(raw, rows, Path(args.md), decision_name, notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

