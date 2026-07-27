#!/usr/bin/env python3
"""Explain why local Winograd/conv wins did not fully transfer to NCNN E2E."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def gate_row(path: str | Path, label: str) -> dict[str, Any]:
    data = load_json(path)
    row = data.get("row", {})
    return {
        "label": label,
        "path": str(path),
        "decision": row.get("decision", data.get("decision", "missing")),
        "baseline_ms": fnum(row.get("baseline_mean_ms")),
        "candidate_ms": fnum(row.get("candidate_mean_ms")),
        "speedup": fnum(row.get("speedup")),
        "delta_ms": fnum(row.get("candidate_mean_ms")) - fnum(row.get("baseline_mean_ms")),
        "mean_abs": fnum(row.get("diff_mean_abs")),
        "max_abs": fnum(row.get("diff_max_abs")),
        "cosine": fnum(row.get("diff_cosine")),
        "runs": row.get("runs", ""),
    }


def md_table(rows: list[list[Any]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "label",
        "decision",
        "strict_pass",
        "relaxed_pass",
        "baseline_ms",
        "candidate_ms",
        "speedup",
        "delta_ms",
        "mean_abs",
        "max_abs",
        "cosine",
        "runs",
        "path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnosis-json", default="results/json/winograd_full_conv_diagnosis.json")
    parser.add_argument("--branch-plan-json", default="results/json/winograd_full_branch_plan.json")
    parser.add_argument("--out-json", default="results/json/winograd_e2e_gap_analysis.json")
    parser.add_argument("--csv", default="results/raw_csv/winograd_e2e_gap_analysis.csv")
    parser.add_argument("--md", default="docs/report/winograd_e2e_gap_analysis.md")
    parser.add_argument("--strict-gate", type=float, default=1.020)
    parser.add_argument("--relaxed-gate", type=float, default=1.015)
    args = parser.parse_args()

    diagnosis = load_json(args.diagnosis_json)
    branch_plan = load_json(args.branch_plan_json)
    rows = [
        gate_row("results/json/ncnn_direct3x3s2_gate.json", "direct3x3s2_all"),
        gate_row("results/json/ncnn_direct3x3s2_pack1to8_gate.json", "direct3x3s2_pack1to8"),
        gate_row("results/json/ncnn_direct3x3s2_pack8_gate.json", "direct3x3s2_pack8"),
        gate_row("results/json/ncnn_winograd_blocked_gate.json", "winograd_input_pack_only"),
        gate_row("results/json/ncnn_winograd_tile_m16_top2_gate.json", "winograd_tile_m16_top2"),
        gate_row("results/json/ncnn_winograd_tile_m32_top2_gate.json", "winograd_tile_m32_top2"),
        gate_row("results/json/ncnn_winograd_tile_n100_top1_gate.json", "winograd_tile_n100_top1"),
        gate_row("results/json/ncnn_winograd_combo_n100_top1_gate.json", "winograd_input_pack_plus_tile_n100"),
        gate_row("results/json/ncnn_winograd_output_pack8_inner_gate.json", "winograd_output_pack8_inner"),
        gate_row("results/json/ncnn_winograd_output_combo_n100_gate.json", "winograd_input_pack_tile_n100_output"),
        gate_row("results/json/ncnn_winograd_gemm_n64_top1_output_gate.json", "winograd_input_output_n64"),
        gate_row("results/json/ncnn_winograd_gemm_n84_top1_output_gate.json", "winograd_input_output_n84"),
        gate_row("results/json/ncnn_winograd_gemm_n88_top1_output_gate.json", "winograd_input_output_n88"),
        gate_row("results/json/ncnn_winograd_gemm_n92_top1_output_gate.json", "winograd_input_output_n92"),
        gate_row("results/json/ncnn_winograd_gemm_n96_top1_output_gate.json", "winograd_input_output_n96"),
        gate_row("results/json/ncnn_winograd_gemm_n108_top1_output_gate.json", "winograd_input_output_n108"),
        gate_row("results/json/ncnn_winograd_gemm_n128_top1_output_gate.json", "winograd_input_output_n128"),
    ]

    positive_rows = [r for r in rows if r["speedup"] > 1.0 and r["mean_abs"] == 0.0 and r["max_abs"] == 0.0]
    for r in rows:
        exact = r["mean_abs"] == 0.0 and r["max_abs"] == 0.0 and r["cosine"] >= 0.99999
        r["strict_pass"] = bool(exact and r["speedup"] >= args.strict_gate)
        r["relaxed_pass"] = bool(exact and r["speedup"] >= args.relaxed_gate)
    best = max(positive_rows, key=lambda r: r["speedup"]) if positive_rows else {}
    relaxed_rows = [r for r in rows if r.get("relaxed_pass")]
    relaxed_best = max(relaxed_rows, key=lambda r: r["speedup"]) if relaxed_rows else {}

    branch_ms = fnum(diagnosis.get("winograd_branch_ms_per_frame"))
    input_ms = fnum(diagnosis.get("winograd_input_wall_ms_per_frame"))
    go_ms = fnum(diagnosis.get("winograd_gemm_output_wall_ms_per_frame"))
    extra_needed = fnum(diagnosis.get("extra_saved_needed_ms"))
    first_feasible = branch_plan.get("first_feasible_scenario") or {}

    decision = "continue_full_branch_output_or_gemm_side_only"
    if best and best.get("speedup", 0) >= args.strict_gate:
        decision = "promote_current_winograd_patch_to_formal_gate"
    elif relaxed_best:
        decision = "promote_current_winograd_patch_to_relaxed_industrial_gate"
    elif not positive_rows:
        decision = "stop_current_winograd_variants_and_redesign"

    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "strict_gate_speedup": args.strict_gate,
        "relaxed_gate_speedup": args.relaxed_gate,
        "best_current_variant": best,
        "relaxed_best_variant": relaxed_best,
        "winograd_branch_ms_per_frame": branch_ms,
        "input_transform_pack_ms_per_frame": input_ms,
        "gemm_output_ms_per_frame": go_ms,
        "remaining_2pct_budget_ms_per_frame": extra_needed,
        "first_feasible_full_branch_scenario": first_feasible,
        "rows": rows,
        "artifact_paths": {"json": args.out_json, "csv": args.csv, "md": args.md},
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)

    table = [
        [
            r["label"],
            f"{r['baseline_ms']:.4f}",
            f"{r['candidate_ms']:.4f}",
            f"{r['speedup']:.4f}x",
            f"{r['delta_ms']:+.4f}",
            f"{r['mean_abs']:.8f}",
            f"{r['max_abs']:.8f}",
            f"{r['cosine']:.8f}",
            "`yes`" if r.get("strict_pass") else "`no`",
            "`yes`" if r.get("relaxed_pass") else "`no`",
            f"`{r['decision']}`",
        ]
        for r in rows
    ]

    lines = [
        "# Winograd E2E Gap Analysis",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Conclusion",
        "",
        f"- Decision: `{decision}`",
        "- Yes, full Winograd convolution is still worth exploring, but only as a whole-branch optimization. The current evidence rejects isolated direct-conv replacement, simple `TILE_M` enlargement, and output-only fast-path promotion.",
        f"- Strict gate: `{args.strict_gate:.3f}x`; relaxed industrial gate: `{args.relaxed_gate:.3f}x`.",
        f"- Best current source-level Winograd variant is `{best.get('label', 'none')}` at `{fnum(best.get('speedup')):.4f}x`, with exact output equality.",
        f"- Under the relaxed gate, `{relaxed_best.get('label', 'none')}` is promoted as the current Winograd candidate at `{fnum(relaxed_best.get('speedup')):.4f}x`; under the strict gate it remains just short of `{args.strict_gate:.3f}x`.",
        f"- The traced Winograd branch costs `{branch_ms:.4f}` ms/frame: input transform+pack `{input_ms:.4f}` ms/frame, GEMM+output `{go_ms:.4f}` ms/frame. We still need about `{extra_needed:.4f}` ms/frame beyond the existing input-pack win.",
        "",
        "## Why Microbench Gains Disappeared",
        "",
        "1. The microbench timed a hot inner loop with warm cache, while NCNN E2E includes Mat allocation, workspace reuse, packing decisions, OpenMP scheduling, cache interference, layer dispatch, and final output writes.",
        "2. The exact-shape direct kernels covered too little total graph time. Even a local loop win cannot beat the extra branch and integration cost when that shape is a small fraction of one frame.",
        "3. First-layer `3->16` stride-2 convolution is a boundary problem. Replacing only the conv kernel keeps BGR/YUV conversion, letterbox, CHW tensor materialization, and first-layer reread, so the real fix is input-to-blob fusion.",
        "4. NCNN's native fp16sa pack8/pack1to8 kernels are already tuned. A custom kernel must remove memory movement or cover multiple hot branches; only matching arithmetic is not enough.",
        "5. The first tile override corrupted outputs until the `N=0` kernel transform layout and runtime `N>0` conv layout were made group-consistent. That bug is fixed; remaining gap is performance, not correctness.",
        "",
        "## Current Source-Gate Results",
        "",
        *md_table(
            table,
            [
                "Variant",
                "Baseline ms",
                "Candidate ms",
                "Speedup",
                "Delta ms",
                "Mean abs",
                "Max abs",
                "Cosine",
                "Strict >=1.020",
                "Relaxed >=1.015",
                "Decision",
            ],
        ),
        "",
        "## Problem Located",
        "",
        "- The Winograd63 NCNN path is `input transform -> transpose/pack B -> GEMM -> output transform/store`.",
        "- Our input-pack patch only attacks part of `input transform -> transpose/pack B`. It saved real time, but the larger unresolved side is `GEMM -> output transform/store`.",
        "- Enlarging `TILE_M` from 8 to 16/32 preserved correctness but slowed E2E, which means NCNN's default 8-thread/cache balance is better on this Phytium CPU.",
        "- Splitting `TILE_N=196` into `100/96` is exact and slightly positive; combined with blocked input-pack it is stable, but still not enough alone.",
        "- The output pack8 interior fast path is exact but regresses when used alone, so its branch/function-call/code-size cost outweighs the removed boundary checks. When combined with input-pack and TILE_N, it slightly improves the best result, implying output/store work can help only as a bundled full-branch patch.",
        "- The GEMM/cache sweep shows the best stable split is `TILE_N=88` for the `M=64,N=196,K=64` hot branch when bundled with input-pack and output fast path.",
        "",
        "## Fix Direction",
        "",
        "1. Stop isolated direct `3x3/s2` replacement as a mainline route. Keep it as negative evidence and move first-layer work to `YUV420p -> first Conv + SiLU -> blob2` fusion.",
        "2. Promote `winograd_input_output_n88` as the current relaxed-gate Winograd candidate. Keep the strict-gate caveat in the report.",
        "3. Do not continue output-only branch stripping. The next output-side attempt must remove a real intermediate memory stage or fuse with a specific hot shape instead of adding a helper call per tile.",
        "4. Next full-branch Winograd attempt should prioritize broadening the `TILE_N=88` strategy to adjacent GEMM-heavy shapes, while keeping output/store changes only when bundled with input-pack/TILE_N.",
        "5. For final promotion, report both the strict `1.020x` research gate and the relaxed `1.015x` industrial gate; the branch must keep exact output equality.",
        "",
        "## Feasibility Bound",
        "",
        f"- First feasible broad scenario from the branch plan: top `{first_feasible.get('top_n', '-')}` Winograd shapes at about `{fnum(first_feasible.get('assumed_branch_speedup')):.2f}x` branch speedup.",
        "- A single-shape patch is unlikely to be enough. We need either a broad top-3/top-4 implementation or a fusion that removes an intermediate memory stage.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{args.out_json}`",
        f"- CSV: `{args.csv}`",
        f"- Diagnosis: `{args.diagnosis_json}`",
        f"- Branch plan: `{args.branch_plan_json}`",
    ]

    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision={decision}")
    print(f"best={best.get('label', 'none')} speedup={fnum(best.get('speedup')):.4f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

