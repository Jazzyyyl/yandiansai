#!/usr/bin/env python3
"""Summarize Winograd tile override gate experiments."""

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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def md_table(rows: list[list[Any]], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", default="m16_top2,m32_top2,n100_top1")
    parser.add_argument("--out-json", default="results/json/winograd_tile_override_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/winograd_tile_override_summary.csv")
    parser.add_argument("--md", default="docs/report/winograd_tile_override_summary.md")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for preset in [x.strip() for x in args.presets.split(",") if x.strip()]:
        path = Path(f"results/json/ncnn_winograd_tile_{preset}_gate.json")
        if not path.exists():
            continue
        data = load_json(path)
        row = data.get("row", {})
        rows.append(
            {
                "preset": preset,
                "decision": row.get("decision", data.get("decision", "")),
                "baseline_ms": fnum(row.get("baseline_mean_ms")),
                "candidate_ms": fnum(row.get("candidate_mean_ms")),
                "speedup": fnum(row.get("speedup")),
                "delta_ms": fnum(row.get("candidate_mean_ms")) - fnum(row.get("baseline_mean_ms")),
                "mean_abs": fnum(row.get("diff_mean_abs")),
                "max_abs": fnum(row.get("diff_max_abs")),
                "cosine": fnum(row.get("diff_cosine")),
                "source_json": str(path),
            }
        )

    exact_rows = [r for r in rows if r["mean_abs"] == 0 and r["max_abs"] == 0 and r["cosine"] >= 0.999999]
    positive_rows = [r for r in exact_rows if r["speedup"] >= 1.0]
    if not rows:
        decision = "blocked_no_tile_gate_inputs"
    elif positive_rows and max(r["speedup"] for r in positive_rows) >= 1.02:
        decision = "continue_tile_override_with_formal_gate"
    elif positive_rows:
        decision = "positive_below_gate_hold_tile_n_only"
    else:
        decision = "reject_tile_m_override_branch_keep_as_negative_result"

    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "rows": rows,
        "artifact_paths": {"json": args.out_json, "csv": args.csv, "md": args.md},
        "interpretation": [
            "Tile overrides must be consistent between N=0 kernel transform and N>0 runtime convolution.",
            "Because N=0 does not identify runtime tile count, overrides must cover all runtime N values sharing the same M/K weight-layout group.",
            "After group-consistent coverage, m16/m32 top2 variants are output-exact but slower, implying NCNN's TILE_M=8 preserves better 8-thread parallelism/cache balance for these shapes.",
        ],
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
        fields = ["preset", "decision", "baseline_ms", "candidate_ms", "speedup", "delta_ms", "mean_abs", "max_abs", "cosine", "source_json"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    table = [
        [
            r["preset"],
            f"{r['baseline_ms']:.4f}",
            f"{r['candidate_ms']:.4f}",
            f"{r['speedup']:.4f}x",
            f"{r['delta_ms']:+.4f}",
            f"{r['mean_abs']:.8f}",
            f"{r['max_abs']:.8f}",
            f"{r['cosine']:.8f}",
            f"`{r['decision']}`",
        ]
        for r in rows
    ]
    lines = [
        "# Winograd Tile Override Summary",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision}`",
        "- `m16_top2` and `m32_top2` use group-consistent coverage for all `M=64,K=64` runtime N values: `196`, `16`, and `49`.",
        "- `n100_top1` keeps `TILE_M=8` and only splits the top `N=196` shape into `100/96`, so it does not require broader `M/K` regrouping.",
        "- This fixes the earlier output corruption caused by inconsistent `N=0` kernel transform and `N>0` runtime conv tile choices.",
        "",
        "## Results",
        "",
        *md_table(
            table,
            ["Preset", "Baseline ms", "Candidate ms", "Speedup", "Delta", "Mean abs", "Max abs", "Cosine", "Decision"],
        ),
        "",
        "## Interpretation",
        "",
        "- The positive lesson is methodological: Winograd tile experiments must be grouped by weight layout (`M/K`), not by a single runtime shape.",
        "- The negative result is technical: increasing `TILE_M` from `8` to `16/32` preserves output but slows E2E, so NCNN's original `TILE_M=8` is better for this 8-thread Phytium run.",
        "- The `TILE_N` split variant is output-exact and slightly positive, but still far below the `1.02x` gate. It can be combined with other Winograd changes, but should not be promoted alone.",
        "- The next Winograd attempt should move to output-transform/store fusion where the diagnosis shows nontrivial output work, or combine the small `TILE_N` win with the earlier blocked input-pack patch in a single isolated source tree.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{args.out_json}`",
        f"- CSV: `{args.csv}`",
    ]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision={decision}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

