#!/usr/bin/env python3
"""Summarize layout copy microbench results for NCNN Slice/Concat optimization."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def speedup(base_ms: float | None, other_ms: float | None) -> float | None:
    if not base_ms or not other_ms:
        return None
    return base_ms / other_ms


def enrich(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = data.get("rows", [])
    memcpy_by_shape = {
        row["shape"]: row
        for row in rows
        if row.get("kernel") == "memcpy" and row.get("mean_ms")
    }
    enriched: list[dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        base = memcpy_by_shape.get(row.get("shape", ""))
        out["speedup_vs_memcpy"] = speedup(base.get("mean_ms") if base else None, row.get("mean_ms"))
        enriched.append(out)
    return enriched


def shape_decisions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    shapes = sorted({row["shape"] for row in rows})
    decisions: list[dict[str, Any]] = []
    for shape in shapes:
        group = [row for row in rows if row["shape"] == shape]
        base = next((row for row in group if row.get("kernel") == "memcpy"), None)
        non_mem = [row for row in group if row.get("kernel") != "memcpy"]
        best = min(group, key=lambda row: row.get("mean_ms") or 1e99)
        best_non_mem = min(non_mem, key=lambda row: row.get("mean_ms") or 1e99) if non_mem else None
        decisions.append(
            {
                "shape": shape,
                "op": group[0].get("op") if group else "-",
                "memcpy_ms": base.get("mean_ms") if base else None,
                "best_kernel": best.get("kernel"),
                "best_ms": best.get("mean_ms"),
                "best_speedup_vs_memcpy": best.get("speedup_vs_memcpy"),
                "best_non_memcpy_kernel": best_non_mem.get("kernel") if best_non_mem else None,
                "best_non_memcpy_ms": best_non_mem.get("mean_ms") if best_non_mem else None,
                "best_non_memcpy_speedup_vs_memcpy": best_non_mem.get("speedup_vs_memcpy") if best_non_mem else None,
                "bytes_per_iter": group[0].get("bytes_per_iter") if group else None,
            }
        )
    return decisions


def decide(shape_rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    positive = [
        row
        for row in shape_rows
        if row.get("best_non_memcpy_kernel")
        and (row.get("best_non_memcpy_speedup_vs_memcpy") or 0.0) >= 1.10
    ]
    regress = [
        row
        for row in shape_rows
        if row.get("best_non_memcpy_kernel")
        and (row.get("best_non_memcpy_speedup_vs_memcpy") or 0.0) < 0.95
    ]
    global_best_non_mem = sum(1 for row in shape_rows if row.get("best_kernel") != "memcpy")

    notes = [
        f"positive_non_memcpy_shapes={len(positive)}/{len(shape_rows)}",
        f"best_kernel_non_memcpy_shapes={global_best_non_mem}/{len(shape_rows)}",
        f"regressed_non_memcpy_shapes={len(regress)}/{len(shape_rows)}",
    ]
    if len(positive) >= max(3, len(shape_rows) // 2) and not regress:
        return "promote_neon_copy_kernel_candidate", notes
    if positive:
        return "hold_copy_microkernel_mixed_prioritize_real_ncnn_patch_gate", notes
    return "reject_manual_neon_copy_prioritize_graph_copy_elimination", notes


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "shape",
        "op",
        "kernel",
        "bytes_per_iter",
        "runs",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "gbps",
        "speedup_vs_memcpy",
        "checksum",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(data: dict[str, Any], shape_rows: list[dict[str, Any]], all_rows: list[dict[str, Any]], decision_name: str, notes: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Layout Copy Microbench",
        "",
        "## Purpose",
        "",
        "This experiment checks whether the high-share NCNN Slice/Concat layout bucket should be optimized by hand-written copy kernels or by avoiding the copies structurally.",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---:|",
        f"| has_neon | {data.get('has_neon', '-') } |",
        f"| warmup | {data.get('warmup', '-') } |",
        f"| runs | {data.get('runs', '-') } |",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision_name}`",
    ]
    for note in notes:
        lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "Promotion rule: use a custom NEON copy kernel only if at least half of representative shapes, and at least three shapes, beat `memcpy` by >= 1.10x without broad regression.",
            "",
            "## Shape Winners",
            "",
            "| Shape | Op | Bytes/iter | memcpy ms | Best kernel | Best ms | Best speedup | Best non-memcpy | Non-memcpy speedup |",
            "|---|---|---:|---:|---|---:|---:|---|---:|",
        ]
    )
    for row in shape_rows:
        lines.append(
            "| {shape} | {op} | {bytes_per_iter} | {memcpy_ms} | {best_kernel} | {best_ms} | {best_speedup} | {best_non_memcpy_kernel} | {best_non_memcpy_speedup} |".format(
                shape=row.get("shape"),
                op=row.get("op"),
                bytes_per_iter=row.get("bytes_per_iter"),
                memcpy_ms=fmt(row.get("memcpy_ms"), 6),
                best_kernel=row.get("best_kernel"),
                best_ms=fmt(row.get("best_ms"), 6),
                best_speedup=fmt(row.get("best_speedup_vs_memcpy"), 4),
                best_non_memcpy_kernel=row.get("best_non_memcpy_kernel"),
                best_non_memcpy_speedup=fmt(row.get("best_non_memcpy_speedup_vs_memcpy"), 4),
            )
        )

    lines.extend(
        [
            "",
            "## Full Rows",
            "",
            "| Shape | Kernel | mean ms | p50 ms | p95 ms | GB/s | Speedup vs memcpy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in all_rows:
        lines.append(
            f"| {row.get('shape')} | {row.get('kernel')} | {fmt(row.get('mean_ms'), 6)} | {fmt(row.get('p50_ms'), 6)} | {fmt(row.get('p95_ms'), 6)} | {fmt(row.get('gbps'), 3)} | {fmt(row.get('speedup_vs_memcpy'), 4)} |"
        )

    lines.extend(
        [
            "",
            "## Implication For Mainline",
            "",
            "- If this report rejects manual copy kernels, the next optimization should target graph-level copy elimination: C2f/neck Slice+Concat rewrite, tail cut earlier than layout-heavy blobs, or model-structure variants that reduce feature-split copies.",
            "- If this report promotes a copy kernel, it still needs a real NCNN patched E2E gate because microbench memory bandwidth does not automatically translate to graph-level speedup.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="results/json/layout_copy_microbench_raw.json")
    parser.add_argument("--out-json", default="results/json/layout_copy_microbench.json")
    parser.add_argument("--csv", default="results/raw_csv/layout_copy_microbench.csv")
    parser.add_argument("--md", default="docs/report/layout_copy_microbench.md")
    args = parser.parse_args()

    raw_path = Path(args.json)
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = enrich(data)
    shape_rows = shape_decisions(rows)
    decision_name, notes = decide(shape_rows)

    out = {
        "raw_json": str(raw_path),
        "decision": decision_name,
        "notes": notes,
        "shape_decisions": shape_rows,
        "rows": rows,
        "artifact_paths": {
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(rows, Path(args.csv))
    write_md(data, shape_rows, rows, decision_name, notes, Path(args.md))
    print(f"decision={decision_name}")
    print(f"json={args.out_json}")
    print(f"csv={args.csv}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

