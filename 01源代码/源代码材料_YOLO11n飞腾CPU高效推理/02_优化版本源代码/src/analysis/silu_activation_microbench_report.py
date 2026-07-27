#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def fmt(value: Any, digits: int = 6) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args()

    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    variants = data.get("variants", [])
    best_speed = max((float(v.get("speedup_vs_exact", 0.0) or 0.0) for v in variants), default=0.0)
    eligible = [
        v for v in variants
        if v.get("name") != "exact_silu_scalar"
        and float(v.get("speedup_vs_exact", 0.0) or 0.0) >= 1.20
        and float(v.get("p99_abs", 999.0) or 999.0) <= 0.05
    ]
    decision = "microbench_candidate" if eligible else "no_activation_candidate_promoted"

    lines = [
        "# SiLU Activation NEON Microbench",
        "",
        "## Setup",
        "",
        f"- Elements: `{data.get('elements')}`",
        f"- Iterations per repeat: `{data.get('iters')}`",
        f"- Repeats: `{data.get('repeats')}`",
        f"- Distribution: `{data.get('dist')}`",
        f"- NEON compiled: `{data.get('has_neon')}`",
        "",
        "## Results",
        "",
        "| Variant | Mean ms | Speedup vs exact | MAE | p95 abs | p99 abs | Max abs | Cosine |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in variants:
        lines.append(
            f"| `{row.get('name')}` | {fmt(row.get('mean_ms'))} | "
            f"{fmt(row.get('speedup_vs_exact'), 4)}x | {fmt(row.get('mae'))} | "
            f"{fmt(row.get('p95_abs'))} | {fmt(row.get('p99_abs'))} | "
            f"{fmt(row.get('max_abs'))} | {fmt(row.get('cosine'), 8)} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{decision}`.",
            f"- Best raw microbench speedup: `{best_speed:.4f}x`.",
            "- Promotion requires both a strong isolated speedup and a small activation error before patching NCNN source again.",
            "- If no row passes the microbench gate, source-level SiLU work should stay as negative/ablation evidence.",
        ]
    )
    if eligible:
        names = ", ".join(f"`{v.get('name')}`" for v in eligible)
        lines.append(f"- Eligible for a scoped NCNN source patch: {names}.")
    else:
        lines.append("- No candidate passes the combined speed/error gate.")
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "| Gate | Threshold |",
            "|---|---:|",
            "| isolated speedup | >= 1.20x vs exact scalar SiLU |",
            "| p99 abs error | <= 0.05 before any COCO gate |",
            "| model-level promotion | native E2E >= 3% and COCO subset/full pass |",
        ]
    )

    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

