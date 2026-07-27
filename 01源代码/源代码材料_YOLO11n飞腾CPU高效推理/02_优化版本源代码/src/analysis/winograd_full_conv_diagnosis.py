#!/usr/bin/env python3
"""Summarize why local conv kernels did not translate into model-level speedups."""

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
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "rank",
        "key",
        "shape",
        "in",
        "out",
        "branch_ms_total",
        "branch_ms_per_frame",
        "input_wall_ms_per_frame",
        "gemm_output_wall_ms_per_frame",
        "input_share",
        "gemm_output_share",
        "recommendation",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_gate(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = load_json(path)
    row = data.get("row", {})
    return {
        "file": str(path),
        "decision": row.get("decision", data.get("decision", "")),
        "baseline_ms": fnum(row.get("baseline_mean_ms")),
        "candidate_ms": fnum(row.get("candidate_mean_ms")),
        "speedup": fnum(row.get("speedup")),
        "delta_ms": fnum(row.get("candidate_mean_ms")) - fnum(row.get("baseline_mean_ms")),
    }


def md_table(rows: list[list[Any]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winograd-profile", default="results/json/ncnn_winograd_inputsplit_profile.json")
    parser.add_argument("--winograd-source-summary", default="results/json/ncnn_winograd_inputsplit_source_summary.json")
    parser.add_argument("--blocked-gate", default="results/json/ncnn_winograd_blocked_gate.json")
    parser.add_argument("--direct-gate", default="results/json/ncnn_direct3x3s2_gate.json")
    parser.add_argument("--direct-pack1to8-gate", default="results/json/ncnn_direct3x3s2_pack1to8_gate.json")
    parser.add_argument("--direct-pack8-gate", default="results/json/ncnn_direct3x3s2_pack8_gate.json")
    parser.add_argument("--out-json", default="results/json/winograd_full_conv_diagnosis.json")
    parser.add_argument("--csv", default="results/raw_csv/winograd_full_conv_diagnosis_shapes.csv")
    parser.add_argument("--md", default="docs/report/winograd_full_conv_diagnosis.md")
    args = parser.parse_args()

    profile = load_json(args.winograd_profile)
    source = load_json(args.winograd_source_summary)
    bench = source.get("bench", {})
    frames = max(1.0, fnum(bench.get("input_samples"), 1.0) * fnum(bench.get("runs"), 1.0))
    rows_in = profile.get("rows", [])

    shape_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows_in, start=1):
        branch = fnum(row.get("branch_ms"))
        input_wall = fnum(row.get("input_transform_pack_wall_ms"))
        gemm_output = fnum(row.get("gemm_output_wall_ms"))
        shape_rows.append(
            {
                "rank": idx,
                "key": row.get("key", ""),
                "shape": row.get("shape", ""),
                "in": row.get("in", ""),
                "out": row.get("out", ""),
                "branch_ms_total": round(branch, 4),
                "branch_ms_per_frame": round(branch / frames, 6),
                "input_wall_ms_per_frame": round(input_wall / frames, 6),
                "gemm_output_wall_ms_per_frame": round(gemm_output / frames, 6),
                "input_share": round(fnum(row.get("input_wall_share_of_branch")), 4),
                "gemm_output_share": round(fnum(row.get("gemm_output_wall_share_of_branch")), 4),
                "recommendation": row.get("recommendation", ""),
            }
        )

    total_branch = sum(fnum(r.get("branch_ms")) for r in rows_in)
    total_input = sum(fnum(r.get("input_transform_pack_wall_ms")) for r in rows_in)
    total_gemm_output = sum(fnum(r.get("gemm_output_wall_ms")) for r in rows_in)

    blocked = load_gate(Path(args.blocked_gate)) or {}
    direct_gates = [
        g
        for g in [
            load_gate(Path(args.direct_gate)),
            load_gate(Path(args.direct_pack1to8_gate)),
            load_gate(Path(args.direct_pack8_gate)),
        ]
        if g
    ]

    baseline_ms = fnum(blocked.get("baseline_ms"), fnum(bench.get("mean_ms")))
    blocked_candidate = fnum(blocked.get("candidate_ms"))
    blocked_saved = baseline_ms - blocked_candidate if blocked_candidate else 0.0
    target_saved_2pct = baseline_ms - baseline_ms / 1.02 if baseline_ms else 0.0
    extra_needed = max(0.0, target_saved_2pct - blocked_saved)

    summary = {
        "timestamp": time.strftime("%F %T"),
        "frames": frames,
        "bench_mean_ms": fnum(bench.get("mean_ms")),
        "winograd_branch_ms_per_frame": total_branch / frames,
        "winograd_input_wall_ms_per_frame": total_input / frames,
        "winograd_gemm_output_wall_ms_per_frame": total_gemm_output / frames,
        "input_share_of_traced_winograd": total_input / total_branch if total_branch else 0.0,
        "gemm_output_share_of_traced_winograd": total_gemm_output / total_branch if total_branch else 0.0,
        "blocked_gate": blocked,
        "target_saved_2pct_ms": target_saved_2pct,
        "blocked_saved_ms": blocked_saved,
        "extra_saved_needed_ms": extra_needed,
        "direct_gates": direct_gates,
        "shape_rows": shape_rows,
        "artifact_paths": {"json": args.out_json, "csv": args.csv, "md": args.md},
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), shape_rows)

    top = shape_rows[:8]
    direct_table = [
        [
            Path(str(g["file"])).name,
            f"{g['baseline_ms']:.4f}",
            f"{g['candidate_ms']:.4f}",
            f"{g['speedup']:.4f}x",
            f"{g['delta_ms']:+.4f}",
            g["decision"],
        ]
        for g in direct_gates
    ]
    top_table = [
        [
            r["rank"],
            f"`{r['key']}`",
            f"{r['branch_ms_per_frame']:.4f}",
            f"{r['input_wall_ms_per_frame']:.4f}",
            f"{r['gemm_output_wall_ms_per_frame']:.4f}",
            f"{r['input_share']:.1%}",
            f"{r['gemm_output_share']:.1%}",
            f"`{r['recommendation']}`",
        ]
        for r in top
    ]

    lines = [
        "# Winograd Full-Convolution Diagnosis",
        "",
        f"Updated: {summary['timestamp']}",
        "",
        "## Key Finding",
        "",
        "- The existing Winograd patch is correct but too narrow: it optimizes part of the input transform/pack stage, not the full Winograd convolution branch.",
        f"- Traced Winograd hot branches cost about `{summary['winograd_branch_ms_per_frame']:.4f}` ms/frame. Input transform+pack accounts for `{summary['winograd_input_wall_ms_per_frame']:.4f}` ms/frame, while GEMM+output accounts for `{summary['winograd_gemm_output_wall_ms_per_frame']:.4f}` ms/frame.",
        f"- The blocked input-pack source gate saves `{blocked_saved:.4f}` ms/frame (`{blocked.get('speedup', 0):.4f}x`). A `1.02x` gate needs about `{target_saved_2pct:.4f}` ms/frame, leaving another `{extra_needed:.4f}` ms/frame to find.",
        "",
        "## Hot Winograd Shapes",
        "",
        *md_table(
            top_table,
            ["Rank", "Shape", "Branch ms/f", "Input ms/f", "GEMM+Output ms/f", "Input share", "GEMM+Output share", "Recommendation"],
        ),
        "",
        "## Direct 3x3/s2 Source Gates",
        "",
        *md_table(
            direct_table,
            ["Gate", "Baseline ms", "Candidate ms", "Speedup", "Delta ms", "Decision"],
        ),
        "",
        "## Root Causes",
        "",
        "1. Microbench scope was too small. It timed hot loops with warm data, while NCNN E2E includes layer dispatch, Mat allocation, packing checks, cache state, and OpenMP scheduling.",
        "2. Exact-shape direct kernels only cover a small part of the model. Their standalone savings are not large enough to dominate graph-level overhead and branch-code cost.",
        "3. The first `3->16` stride-2 layer is a boundary problem. Replacing only the conv kernel still leaves YUV/BGR decode, letterbox, CHW materialization, and the first input reread in place.",
        "4. NCNN's native fp16sa pack8 kernels are already strong. A handwritten direct kernel must either remove a data movement stage or cover a much larger hot branch to win.",
        "5. The Winograd blocked input-pack patch gave a positive E2E signal because it targets a real memory-layout stage, but it leaves the larger GEMM+output half untouched.",
        "",
        "## Fix Strategy",
        "",
        "- Close isolated `3x3/s2` conv replacement as a mainline route. Keep it only as evidence for the first-layer fusion lower bound.",
        "- Continue K2 only as `YUV420p -> first Conv + SiLU -> blob2`, using the true tail subgraph. This removes a boundary instead of swapping one NCNN kernel for another.",
        "- Continue Winograd only as a full-branch experiment: input transform + packed B layout + GEMM tile + output transform/store. The next implementation must reduce materialized intermediate traffic, not only optimize one transform loop.",
        "- Add branch-level gates before model-level gates: selected Winograd branch `>=1.15x`, tensor E2E `>=1.02x`, output exact or within fp16 tolerance.",
        "- If full-branch Winograd cannot save at least the remaining E2E budget, stop it as a rigorous negative result and move effort back to model-structure reductions.",
        "",
        "## Next Experiment Contract",
        "",
        "1. Select two shapes first: `82x82x8:in64:out64` and `162x162x2:in16:out8`. They represent the high-GEMM and high-input-wall cases.",
        "2. Build an isolated NCNN-style full Winograd branch microbench that includes allocator/workspace, packing checks, OpenMP schedule, input transform, GEMM, output transform, bias/activation, and final store.",
        "3. Prototype output-transform fusion first for the `162x162x2` case, because output work is a large fraction there.",
        "4. Prototype GEMM tile/cache tuning for `82x82x8`, because GEMM dominates there.",
        "5. Promote only if branch and tensor E2E both pass. A microbench-only win is no longer enough.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{args.out_json}`",
        f"- CSV: `{args.csv}`",
        f"- Source profile: `{args.winograd_profile}`",
        f"- Blocked gate: `{args.blocked_gate}`",
    ]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"json={args.out_json}")
    print(f"csv={args.csv}")
    print(f"md={args.md}")
    print(f"winograd_branch_ms_per_frame={summary['winograd_branch_ms_per_frame']:.4f}")
    print(f"extra_saved_needed_ms={extra_needed:.4f}")


if __name__ == "__main__":
    main()

