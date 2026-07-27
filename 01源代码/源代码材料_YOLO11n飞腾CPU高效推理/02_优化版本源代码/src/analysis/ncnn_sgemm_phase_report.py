#!/usr/bin/env python3
"""Summarize NCNN fp16sa SGEMM im2col/GEMM phase timers."""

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
    if "phase_fp16sa_sgemm_im2col" in tag:
        return "im2col"
    if "phase_fp16sa_sgemm_gemm" in tag:
        return "gemm"
    if "branch_fp16sa_sgemm" in tag:
        return "branch"
    return None


def row_key(row: dict[str, Any]) -> str:
    meta = parse_meta(str(row.get("tag", "")))
    parts = [
        row.get("shape", f"{row.get('w')}x{row.get('h')}x{row.get('c')}"),
        f"pack{row.get('elempack')}",
        f"k{meta.get('kw', '-') }x{meta.get('kh', '-')}",
        f"s{meta.get('sw', '-') }x{meta.get('sh', '-')}",
        f"d{meta.get('dw', '-') }x{meta.get('dh', '-')}",
        f"in{meta.get('in', '-')}",
        f"out{meta.get('out', '-')}",
    ]
    return ":".join(str(p) for p in parts)


def classify(row: dict[str, Any]) -> str:
    kw = inum(row.get("kw"))
    kh = inum(row.get("kh"))
    sw = inum(row.get("sw"))
    sh = inum(row.get("sh"))
    dw = inum(row.get("dw"), 1)
    dh = inum(row.get("dh"), 1)
    if kw == 1 and kh == 1 and sw == 1 and sh == 1 and dw == 1 and dh == 1:
        return "1x1_pointwise"
    if kw == 3 and kh == 3 and sw == 2 and sh == 2:
        return "3x3s2_sgemm"
    return "other_sgemm"


def recommendation(row: dict[str, Any]) -> str:
    kind = row["kind"]
    im2col_share = fnum(row.get("im2col_share_of_branch"))
    gemm_share = fnum(row.get("gemm_share_of_branch"))
    branch_ms = fnum(row.get("branch_ms"))
    if kind == "1x1_pointwise" and im2col_share >= 0.15 and branch_ms >= 20:
        return "probe_1x1_bt_bypass_fast_path"
    if kind == "1x1_pointwise" and gemm_share >= 0.75:
        return "probe_pack8_tile_or_microkernel"
    if kind == "3x3s2_sgemm" and im2col_share >= 0.20:
        return "probe_stride2_im2col_layout_reduction"
    if kind == "3x3s2_sgemm":
        return "prefer_structure_or_direct_branch_over_sgemm_patch"
    return "hold_low_priority"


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
                "kw": inum(meta.get("kw")),
                "kh": inum(meta.get("kh")),
                "sw": inum(meta.get("sw")),
                "sh": inum(meta.get("sh")),
                "dw": inum(meta.get("dw"), 1),
                "dh": inum(meta.get("dh"), 1),
                "in": inum(meta.get("in")),
                "out": inum(meta.get("out")),
                "M": inum(meta.get("M")),
                "N": inum(meta.get("N")),
                "K": inum(meta.get("K")),
                "TILE_M": inum(meta.get("TM")),
                "TILE_N": inum(meta.get("TN")),
                "TILE_K": inum(meta.get("TK")),
                "branch_ms": 0.0,
                "im2col_ms": 0.0,
                "gemm_ms": 0.0,
                "branch_calls": 0,
                "im2col_calls": 0,
                "gemm_calls": 0,
            },
        )
        for dst_key, meta_key in [
            ("M", "M"),
            ("N", "N"),
            ("K", "K"),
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
        phase_ms = fnum(row.get("im2col_ms")) + fnum(row.get("gemm_ms"))
        row["phase_ms"] = phase_ms
        row["im2col_share_of_phase"] = fnum(row.get("im2col_ms")) / phase_ms if phase_ms else 0.0
        row["gemm_share_of_phase"] = fnum(row.get("gemm_ms")) / phase_ms if phase_ms else 0.0
        row["im2col_share_of_branch"] = fnum(row.get("im2col_ms")) / branch_ms if branch_ms else 0.0
        row["gemm_share_of_branch"] = fnum(row.get("gemm_ms")) / branch_ms if branch_ms else 0.0
        row["phase_coverage_of_branch"] = phase_ms / branch_ms if branch_ms else 0.0
        row["kind"] = classify(row)
        row["recommendation"] = recommendation(row)
        rows.append(row)
    return sorted(rows, key=lambda r: fnum(r.get("branch_ms")), reverse=True)


def decision(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    top_1x1 = [r for r in rows if r["kind"] == "1x1_pointwise" and fnum(r.get("branch_ms")) >= 20]
    bt_candidates = [r for r in top_1x1 if fnum(r.get("im2col_share_of_branch")) >= 0.15]
    tile_candidates = [r for r in top_1x1 if fnum(r.get("gemm_share_of_branch")) >= 0.75]
    notes = [
        f"top_1x1_shapes={len(top_1x1)}",
        f"bt_bypass_candidates={len(bt_candidates)}",
        f"tile_or_microkernel_candidates={len(tile_candidates)}",
    ]
    if bt_candidates:
        return "probe_1x1_bt_bypass_fast_path", notes
    if tile_candidates:
        return "probe_pack8_tile_or_microkernel_first", notes
    return "hold_sgemm_source_patch_prioritize_structure_or_direct_paths", notes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "kind",
        "shape",
        "elempack",
        "kw",
        "kh",
        "sw",
        "sh",
        "in",
        "out",
        "M",
        "N",
        "K",
        "TILE_M",
        "TILE_N",
        "TILE_K",
        "branch_ms",
        "im2col_ms",
        "gemm_ms",
        "phase_ms",
        "im2col_share_of_branch",
        "gemm_share_of_branch",
        "phase_coverage_of_branch",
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
        "# NCNN FP16SA SGEMM Phase Profile",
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
            "## Top SGEMM Shapes",
            "",
            "| Rank | Kind | Shape | Conv | M/N/K | Tile M/N/K | Branch ms | im2col ms | GEMM ms | im2col/branch | GEMM/branch | Recommendation |",
            "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for i, row in enumerate(rows[:20], 1):
        conv = f"{row['kw']}x{row['kh']}/s{row['sw']} {row['in']}->{row['out']}"
        mnk = f"{row['M']}/{row['N']}/{row['K']}"
        tile = f"{row['TILE_M']}/{row['TILE_N']}/{row['TILE_K']}"
        lines.append(
            f"| {i} | `{row['kind']}` | `{row['shape']}`, pack{row['elempack']} | {conv} | {mnk} | {tile} | "
            f"{fmt(row['branch_ms'])} | {fmt(row['im2col_ms'])} | {fmt(row['gemm_ms'])} | "
            f"{pct(row['im2col_share_of_branch'])} | {pct(row['gemm_share_of_branch'])} | `{row['recommendation']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A high im2col/branch share on 1x1 pointwise shapes supports a BT-packing bypass fast path.",
            "- A high GEMM/branch share means a tile or micro-kernel experiment is more relevant than an im2col rewrite.",
            "- Low phase coverage indicates timer overhead or code outside the two scoped loops; rerun with more iterations before making a source patch decision.",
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
    parser.add_argument("--out-json", default="results/json/ncnn_sgemm_phase_profile.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_sgemm_phase_profile.csv")
    parser.add_argument("--md", default="docs/report/ncnn_sgemm_phase_profile.md")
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

