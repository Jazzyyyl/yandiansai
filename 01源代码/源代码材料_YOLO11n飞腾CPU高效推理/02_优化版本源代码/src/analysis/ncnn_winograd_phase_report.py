#!/usr/bin/env python3
"""Summarize NCNN fp16sa Winograd63 phase timers."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any


META_RE = re.compile(r"\|([A-Za-z_]+)=([^|]+)")


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def inum(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def parse_meta(tag: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in META_RE.finditer(tag)}


def phase_name(tag: str) -> str | None:
    if "phase_fp16sa_winograd63_input_transform_pack_wall" in tag:
        return "input_transform_pack_wall"
    if "phase_fp16sa_winograd63_input_transform_worksum" in tag:
        return "input_transform_worksum"
    if "phase_fp16sa_winograd63_input_transpose_pack_worksum" in tag:
        return "input_transpose_pack_worksum"
    if "phase_fp16sa_winograd63_gemm_output_wall" in tag:
        return "gemm_output_wall"
    if "phase_fp16sa_winograd63_gemm_worksum" in tag:
        return "gemm_worksum"
    if "phase_fp16sa_winograd63_output_transform_worksum" in tag:
        return "output_transform_worksum"
    if "branch_fp16sa_winograd63" in tag:
        return "branch"
    return None


def row_key(row: dict[str, Any]) -> str:
    meta = parse_meta(str(row.get("tag", "")))
    parts = [
        row.get("shape", f"{row.get('w')}x{row.get('h')}x{row.get('c')}"),
        f"pack{row.get('elempack')}",
        f"in{meta.get('in', '-')}",
        f"out{meta.get('out', '-')}",
    ]
    return ":".join(str(p) for p in parts)


def recommendation(row: dict[str, Any]) -> str:
    branch_ms = fnum(row.get("branch_ms"))
    input_share = fnum(row.get("input_wall_share_of_branch"))
    combined_share = fnum(row.get("gemm_output_wall_share_of_branch"))
    output_work_share = fnum(row.get("output_work_share"))
    pack_work_share = fnum(row.get("input_transpose_pack_work_share"))
    transform_work_share = fnum(row.get("input_transform_work_share"))
    if branch_ms < 20:
        return "hold_low_total_time"
    if input_share >= 0.25 and pack_work_share >= 0.35:
        return "probe_input_transform_pack_fusion"
    if input_share >= 0.25 and transform_work_share >= 0.60:
        return "probe_input_transform_kernel_tuning"
    if output_work_share >= 0.35:
        return "probe_output_transform_fusion_or_activation_fusion"
    if combined_share >= 0.70:
        return "probe_winograd_gemm_tile_or_structure_reduction"
    return "hold_profile_more_before_patch"


def collect(summary: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for raw in summary.get("rows", []):
        phase = phase_name(str(raw.get("tag", "")))
        if not phase:
            continue
        meta = parse_meta(str(raw.get("tag", "")))
        key = row_key(raw)
        bucket = buckets.setdefault(
            key,
            {
                "key": key,
                "shape": raw.get("shape", f"{raw.get('w')}x{raw.get('h')}x{raw.get('c')}"),
                "elempack": raw.get("elempack"),
                "in": inum(meta.get("in")),
                "out": inum(meta.get("out")),
                "outw": inum(meta.get("outw")),
                "outh": inum(meta.get("outh")),
                "tiles": inum(meta.get("tiles")),
                "M": inum(meta.get("M")),
                "N": inum(meta.get("N")),
                "K": inum(meta.get("K")),
                "B": inum(meta.get("B")),
                "TILE_M": inum(meta.get("TM")),
                "TILE_N": inum(meta.get("TN")),
                "TILE_K": inum(meta.get("TK")),
                "branch_ms": 0.0,
                "input_transform_pack_wall_ms": 0.0,
                "input_transform_worksum_ms": 0.0,
                "input_transpose_pack_worksum_ms": 0.0,
                "gemm_output_wall_ms": 0.0,
                "gemm_worksum_ms": 0.0,
                "output_transform_worksum_ms": 0.0,
                "branch_calls": 0,
                "input_transform_pack_wall_calls": 0,
                "input_transform_worksum_calls": 0,
                "input_transpose_pack_worksum_calls": 0,
                "gemm_output_wall_calls": 0,
                "gemm_worksum_calls": 0,
                "output_transform_worksum_calls": 0,
            },
        )
        for dst_key, meta_key in [
            ("outw", "outw"),
            ("outh", "outh"),
            ("tiles", "tiles"),
            ("M", "M"),
            ("N", "N"),
            ("K", "K"),
            ("B", "B"),
            ("TILE_M", "TM"),
            ("TILE_N", "TN"),
            ("TILE_K", "TK"),
        ]:
            parsed = inum(meta.get(meta_key))
            if parsed and not inum(bucket.get(dst_key)):
                bucket[dst_key] = parsed
        bucket[f"{phase}_ms"] += fnum(raw.get("total_ms"))
        bucket[f"{phase}_calls"] += inum(raw.get("calls"))

    rows: list[dict[str, Any]] = []
    for row in buckets.values():
        branch_ms = fnum(row.get("branch_ms"))
        input_wall = fnum(row.get("input_transform_pack_wall_ms"))
        combined_wall = fnum(row.get("gemm_output_wall_ms"))
        input_work_total = fnum(row.get("input_transform_worksum_ms")) + fnum(row.get("input_transpose_pack_worksum_ms"))
        work_total = fnum(row.get("gemm_worksum_ms")) + fnum(row.get("output_transform_worksum_ms"))
        row["wall_phase_ms"] = input_wall + combined_wall
        row["input_wall_share_of_branch"] = input_wall / branch_ms if branch_ms else 0.0
        row["gemm_output_wall_share_of_branch"] = combined_wall / branch_ms if branch_ms else 0.0
        row["wall_phase_coverage_of_branch"] = row["wall_phase_ms"] / branch_ms if branch_ms else 0.0
        row["input_transform_work_share"] = fnum(row.get("input_transform_worksum_ms")) / input_work_total if input_work_total else 0.0
        row["input_transpose_pack_work_share"] = fnum(row.get("input_transpose_pack_worksum_ms")) / input_work_total if input_work_total else 0.0
        row["gemm_work_share"] = fnum(row.get("gemm_worksum_ms")) / work_total if work_total else 0.0
        row["output_work_share"] = fnum(row.get("output_transform_worksum_ms")) / work_total if work_total else 0.0
        row["recommendation"] = recommendation(row)
        rows.append(row)
    return sorted(rows, key=lambda r: fnum(r.get("branch_ms")), reverse=True)


def decision(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    hot = [r for r in rows if fnum(r.get("branch_ms")) >= 20]
    input_candidates = [r for r in hot if fnum(r.get("input_wall_share_of_branch")) >= 0.25]
    pack_candidates = [r for r in input_candidates if fnum(r.get("input_transpose_pack_work_share")) >= 0.35]
    transform_candidates = [r for r in input_candidates if fnum(r.get("input_transform_work_share")) >= 0.60]
    output_candidates = [r for r in hot if fnum(r.get("output_work_share")) >= 0.35]
    combined_candidates = [r for r in hot if fnum(r.get("gemm_output_wall_share_of_branch")) >= 0.70]
    notes = [
        f"hot_winograd63_shapes={len(hot)}",
        f"input_transform_pack_candidates={len(input_candidates)}",
        f"input_transpose_pack_work_candidates={len(pack_candidates)}",
        f"input_transform_kernel_candidates={len(transform_candidates)}",
        f"output_transform_work_candidates={len(output_candidates)}",
        f"gemm_output_wall_candidates={len(combined_candidates)}",
    ]
    if pack_candidates:
        return "probe_input_transform_pack_fusion_first", notes
    if transform_candidates:
        return "probe_input_transform_kernel_tuning_first", notes
    if input_candidates:
        return "probe_input_stage_relayout_first", notes
    if output_candidates:
        return "probe_output_transform_fusion_second", notes
    if combined_candidates:
        return "probe_winograd_gemm_tile_or_structure_reduction", notes
    return "hold_winograd_kernel_patch_prioritize_model_structure_or_more_profile", notes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "shape",
        "elempack",
        "in",
        "out",
        "outw",
        "outh",
        "tiles",
        "M",
        "N",
        "K",
        "B",
        "TILE_M",
        "TILE_N",
        "TILE_K",
        "branch_ms",
        "input_transform_pack_wall_ms",
        "input_transform_worksum_ms",
        "input_transpose_pack_worksum_ms",
        "gemm_output_wall_ms",
        "wall_phase_ms",
        "input_wall_share_of_branch",
        "input_transform_work_share",
        "input_transpose_pack_work_share",
        "gemm_output_wall_share_of_branch",
        "wall_phase_coverage_of_branch",
        "gemm_worksum_ms",
        "output_transform_worksum_ms",
        "gemm_work_share",
        "output_work_share",
        "recommendation",
        "key",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def pct(value: Any) -> str:
    return f"{fnum(value) * 100:.2f}%"


def write_md(path: Path, rows: list[dict[str, Any]], out: dict[str, Any]) -> None:
    lines = [
        "# NCNN FP16SA Winograd63 Phase Profile",
        "",
        f"Updated: {out['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{out['decision']}`",
    ]
    for note in out["notes"]:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Top Winograd63 Shapes",
            "",
            "| Rank | Shape | in->out | M/N/K | Tile M/N/K | Branch ms | Input wall ms | GEMM+Output wall ms | Wall coverage | GEMM work | Output work | Recommendation |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for i, row in enumerate(rows[:20], 1):
        mnk = f"{row['M']}/{row['N']}/{row['K']}"
        tile = f"{row['TILE_M']}/{row['TILE_N']}/{row['TILE_K']}"
        lines.append(
            f"| {i} | `{row['shape']}`, pack{row['elempack']} | {row['in']}->{row['out']} | {mnk} | {tile} | "
            f"{fmt(row['branch_ms'])} | {fmt(row['input_transform_pack_wall_ms'])} | {fmt(row['gemm_output_wall_ms'])} | "
            f"{pct(row['wall_phase_coverage_of_branch'])} | {pct(row['gemm_work_share'])} | {pct(row['output_work_share'])} | `{row['recommendation']}` |"
        )
    lines.extend(
        [
            "",
            "## Input Stage Work Split",
            "",
            "| Rank | Shape | Input wall ms | Transform work | Transpose-pack work | Recommendation |",
            "|---:|---|---:|---:|---:|---|",
        ]
    )
    for i, row in enumerate(rows[:20], 1):
        lines.append(
            f"| {i} | `{row['shape']}`, {row['in']}->{row['out']} | {fmt(row['input_transform_pack_wall_ms'])} | "
            f"{pct(row['input_transform_work_share'])} | {pct(row['input_transpose_pack_work_share'])} | `{row['recommendation']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `Input wall` and `GEMM+Output wall` are wall-clock scoped phases and can be compared with branch time.",
            "- `Transform work`, `Transpose-pack work`, `GEMM work`, and `Output work` are thread-summed work scopes inside OpenMP loops; use their ratios only to understand CPU work distribution, not wall-clock share.",
            "- A source-level Winograd patch is justified only if a hot shape has stable wall-time concentration and a plausible fusion target.",
            "",
            "## Artifacts",
            "",
            f"- Summary JSON: `{out['artifact_paths']['json']}`",
            f"- CSV: `{out['artifact_paths']['csv']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--out-json", default="results/json/ncnn_winograd_phase_profile.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_winograd_phase_profile.csv")
    parser.add_argument("--md", default="docs/report/ncnn_winograd_phase_profile.md")
    args = parser.parse_args()

    summary = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    rows = collect(summary)
    decision_name, notes = decision(rows)
    out = {
        "timestamp": time.strftime("%F %T"),
        "source_summary_json": args.summary_json,
        "decision": decision_name,
        "notes": notes,
        "rows": rows,
        "artifact_paths": {"json": args.out_json, "csv": args.csv, "md": args.md},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows, out)
    print(f"decision={decision_name}")
    print(f"json={args.out_json}")
    print(f"csv={args.csv}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

