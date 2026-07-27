#!/usr/bin/env python3
"""Build an execution plan for full-branch Winograd optimization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def pct(value: Any) -> str:
    return f"{fnum(value) * 100:.1f}%"


def choose_track(row: dict[str, Any]) -> str:
    input_share = fnum(row.get("input_share"))
    go_share = fnum(row.get("gemm_output_share"))
    input_ms = fnum(row.get("input_wall_ms_per_frame"))
    go_ms = fnum(row.get("gemm_output_wall_ms_per_frame"))
    output_share = fnum(row.get("output_work_share"))
    gemm_share = fnum(row.get("gemm_work_share"))
    if input_share >= 0.40 and output_share >= 0.30:
        return "K3-A input_pack_plus_output_transform"
    if go_share >= 0.65 and gemm_share >= 0.80:
        return "K3-B gemm_tile_cache"
    if input_ms >= 0.25 and go_ms >= 0.25:
        return "K3-C full_branch_layout"
    return "K3-D hold_or_batch_with_neighbor"


def required_speedup(branch_ms: float, required_save: float) -> float:
    if branch_ms <= 0:
        return math.inf
    if required_save >= branch_ms:
        return math.inf
    return branch_ms / (branch_ms - required_save)


def cumulative_scenarios(rows: list[dict[str, Any]], required_save: float) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for n in [1, 2, 3, 4, 6, 8, len(rows)]:
        selected = rows[:n]
        total_branch = sum(fnum(r.get("branch_ms_per_frame")) for r in selected)
        for branch_speedup in [1.05, 1.08, 1.10, 1.15, 1.20]:
            saved = total_branch * (1.0 - 1.0 / branch_speedup)
            scenarios.append(
                {
                    "top_n": n,
                    "assumed_branch_speedup": branch_speedup,
                    "covered_branch_ms_per_frame": total_branch,
                    "saved_ms_per_frame": saved,
                    "meets_remaining_budget": saved >= required_save,
                }
            )
    return scenarios


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows: list[list[Any]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnosis-json", default="results/json/winograd_full_conv_diagnosis.json")
    parser.add_argument("--profile-json", default="results/json/ncnn_winograd_inputsplit_profile.json")
    parser.add_argument("--out-json", default="results/json/winograd_full_branch_plan.json")
    parser.add_argument("--candidate-csv", default="results/raw_csv/winograd_full_branch_candidates.csv")
    parser.add_argument("--scenario-csv", default="results/raw_csv/winograd_full_branch_scenarios.csv")
    parser.add_argument("--md", default="docs/report/winograd_full_branch_plan.md")
    args = parser.parse_args()

    diagnosis = load_json(args.diagnosis_json)
    profile = load_json(args.profile_json)
    extra_needed = fnum(diagnosis.get("extra_saved_needed_ms"))
    blocked_saved = fnum(diagnosis.get("blocked_saved_ms"))
    target_saved = fnum(diagnosis.get("target_saved_2pct_ms"))
    rows_by_key = {str(r.get("key")): r for r in profile.get("rows", [])}

    candidates: list[dict[str, Any]] = []
    for row in diagnosis.get("shape_rows", []):
        key = str(row.get("key"))
        prof = rows_by_key.get(key, {})
        branch_ms = fnum(row.get("branch_ms_per_frame"))
        input_ms = fnum(row.get("input_wall_ms_per_frame"))
        go_ms = fnum(row.get("gemm_output_wall_ms_per_frame"))
        req = required_speedup(branch_ms, extra_needed)
        track = choose_track({**row, **prof})
        branch_gate = 1.15 if track.startswith("K3-A") or track.startswith("K3-C") else 1.10
        expected_save_at_gate = branch_ms * (1.0 - 1.0 / branch_gate) if branch_gate > 1.0 else 0.0
        candidates.append(
            {
                **row,
                "M": prof.get("M"),
                "N": prof.get("N"),
                "K": prof.get("K"),
                "TILE_M": prof.get("TILE_M"),
                "TILE_N": prof.get("TILE_N"),
                "TILE_K": prof.get("TILE_K"),
                "gemm_work_share": fnum(prof.get("gemm_work_share")),
                "output_work_share": fnum(prof.get("output_work_share")),
                "track": track,
                "required_speedup_if_alone": req,
                "branch_gate": branch_gate,
                "expected_save_at_gate_ms": expected_save_at_gate,
                "single_shape_can_meet_remaining_budget": expected_save_at_gate >= extra_needed,
            }
        )

    scenarios = cumulative_scenarios(candidates, extra_needed)
    feasible = [s for s in scenarios if s["meets_remaining_budget"]]
    first_feasible = min(feasible, key=lambda s: (s["top_n"], s["assumed_branch_speedup"])) if feasible else None

    decision = "execute_k3_full_branch_two_track_probe"
    if not first_feasible:
        decision = "hold_k3_budget_not_feasible_without_broad_rewrite"

    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "target_saved_2pct_ms": target_saved,
        "blocked_saved_ms": blocked_saved,
        "extra_saved_needed_ms": extra_needed,
        "first_feasible_scenario": first_feasible,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "scenarios": scenarios,
        "artifact_paths": {
            "json": args.out_json,
            "candidate_csv": args.candidate_csv,
            "scenario_csv": args.scenario_csv,
            "md": args.md,
        },
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        Path(args.candidate_csv),
        candidates,
        [
            "rank",
            "key",
            "shape",
            "in",
            "out",
            "M",
            "N",
            "K",
            "TILE_M",
            "TILE_N",
            "TILE_K",
            "branch_ms_per_frame",
            "input_wall_ms_per_frame",
            "gemm_output_wall_ms_per_frame",
            "input_share",
            "gemm_output_share",
            "gemm_work_share",
            "output_work_share",
            "track",
            "required_speedup_if_alone",
            "branch_gate",
            "expected_save_at_gate_ms",
            "single_shape_can_meet_remaining_budget",
        ],
    )
    write_csv(
        Path(args.scenario_csv),
        scenarios,
        [
            "top_n",
            "assumed_branch_speedup",
            "covered_branch_ms_per_frame",
            "saved_ms_per_frame",
            "meets_remaining_budget",
        ],
    )

    top_rows = candidates[:10]
    scenario_rows = scenarios[:]
    scenario_rows = [s for s in scenario_rows if s["top_n"] in [1, 2, 3, 4, 6]]

    md_lines = [
        "# Winograd Full-Branch Optimization Plan",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision}`",
        f"- Existing blocked input-pack saved `{blocked_saved:.4f}` ms/frame.",
        f"- Remaining saving needed for `1.02x` tensor E2E gate: `{extra_needed:.4f}` ms/frame.",
    ]
    if first_feasible:
        md_lines.append(
            f"- First feasible broad target: top `{first_feasible['top_n']}` Winograd shapes at about "
            f"`{first_feasible['assumed_branch_speedup']:.2f}x` branch speedup."
        )
    md_lines.extend(
        [
            "",
            "## Candidate Shapes",
            "",
            *md_table(
                [
                    [
                        r["rank"],
                        f"`{r['key']}`",
                        fmt(r["branch_ms_per_frame"]),
                        fmt(r["input_wall_ms_per_frame"]),
                        fmt(r["gemm_output_wall_ms_per_frame"]),
                        pct(r["gemm_work_share"]),
                        pct(r["output_work_share"]),
                        f"`{r['track']}`",
                        "inf" if math.isinf(fnum(r["required_speedup_if_alone"])) else f"{fnum(r['required_speedup_if_alone']):.2f}x",
                    ]
                    for r in top_rows
                ],
                [
                    "Rank",
                    "Shape",
                    "Branch ms/f",
                    "Input ms/f",
                    "GEMM+Output ms/f",
                    "GEMM work",
                    "Output work",
                    "Track",
                    "Req speed if alone",
                ],
            ),
            "",
            "## Budget Scenarios",
            "",
            *md_table(
                [
                    [
                        s["top_n"],
                        f"{s['assumed_branch_speedup']:.2f}x",
                        fmt(s["covered_branch_ms_per_frame"]),
                        fmt(s["saved_ms_per_frame"]),
                        "`pass`" if s["meets_remaining_budget"] else "`hold`",
                    ]
                    for s in scenario_rows
                ],
                ["Top-N", "Branch speedup", "Covered ms/f", "Saved ms/f", "Budget"],
            ),
            "",
            "## Execution Tracks",
            "",
            "### K3-A: Input-Pack + Output Transform",
            "",
            "- Target shapes: `162x162x2:in16->out8` and `82x82x4:in32->out16`.",
            "- Reason: input wall and output work are both material enough that a full-branch fusion can beat transform-only patches.",
            "- Patch idea: keep blocked local BT generation, then reduce output transform/store traffic by making output tiles write contiguous pack8 rows with fewer temporary top_tile writes.",
            "",
            "### K3-B: GEMM Tile/Cache",
            "",
            "- Target shapes: `82x82x8:in64->out64`, `22x22x8:in64->out64`, and `42x42x16:in128->out64`.",
            "- Reason: GEMM dominates these branches; transform-only work cannot move E2E enough.",
            "- Patch idea: evaluate TILE_N/TILE_M alternatives and cache blocking around `conv3x3s1_winograd_gemm_transB_packed_tile_fp16sa` while preserving NCNN's packed layout.",
            "",
            "### K3-C: Full-Branch Layout",
            "",
            "- Target: top 3-4 shapes as a group, not isolated one-shape wins.",
            "- Reason: current evidence says a single shape would require unrealistic speedup; broad coverage is needed for E2E.",
            "- Patch idea: combine blocked input-pack with one GEMM/output-side change, then gate at tensor E2E before any COCO/video claim.",
            "",
            "## Gate",
            "",
            "- Branch-level selected shape speedup: `>=1.15x` for K3-A/K3-C or `>=1.10x` for GEMM tile probes.",
            "- Tensor E2E over baseline NCNN: `>=1.02x`.",
            "- Output consistency: exact or fp16-safe tolerance before any accuracy benchmark.",
            "- If top-4 shapes cannot save at least the remaining budget, stop Winograd source patching as a negative result.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{args.out_json}`",
            f"- Candidate CSV: `{args.candidate_csv}`",
            f"- Scenario CSV: `{args.scenario_csv}`",
        ]
    )
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"decision={decision}")
    print(f"extra_saved_needed_ms={extra_needed:.4f}")
    if first_feasible:
        print(
            "first_feasible="
            f"top{first_feasible['top_n']}@{first_feasible['assumed_branch_speedup']:.2f}x "
            f"saved={first_feasible['saved_ms_per_frame']:.4f}"
        )
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

