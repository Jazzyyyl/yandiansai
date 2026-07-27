from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


DEFAULT_PROFILES = [
    ("global16", (16, 16, 16), "Original YOLO11n DFL budget baseline."),
    ("global12", (12, 12, 12), "Existing DRP12-B global-compression baseline."),
    ("pl_a_conservative_16_12_8", (16, 12, 8), "Keep P3 intact; compress only medium/large-object levels."),
    ("pl_b_accuracy_16_14_10", (16, 14, 10), "Accuracy-first probe; expected speed gain is small."),
    ("pl_c_balanced_14_12_8", (14, 12, 8), "Primary balanced candidate: moderate P3 compression plus strong P5 compression."),
    ("pl_d_speed_12_10_8", (12, 10, 8), "Speed-first candidate; tests whether P4/P5 can absorb more compression."),
    ("pl_e_p3safe_16_10_8", (16, 10, 8), "P3-safe speed probe; isolates P4/P5 compression value."),
    ("pl_f_tail_12_12_8", (12, 12, 8), "Near-DRP12 candidate with extra large-object tail compression."),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute D3 per-level RegMax profile costs")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--nc", type=int, default=80)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Optional custom profile name:p3,p4,p5. Can be repeated.",
    )
    parser.add_argument("--json", default="results/json/d3_per_level_regmax_profiles.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_per_level_regmax_profiles.csv")
    parser.add_argument("--md", default="docs/report/d3_per_level_regmax_plan.md")
    return parser.parse_args()


def parse_ints(raw: str) -> List[int]:
    values = [int(x.strip()) for x in raw.replace(";", ",").split(",") if x.strip()]
    if not values:
        raise ValueError(f"empty integer list: {raw!r}")
    return values


def parse_profile(raw: str) -> Tuple[str, Tuple[int, int, int], str]:
    if ":" not in raw:
        raise ValueError(f"profile must be name:p3,p4,p5, got {raw!r}")
    name, values = raw.split(":", 1)
    regs = parse_ints(values)
    if len(regs) != 3:
        raise ValueError(f"profile {name!r} must contain 3 regmax values, got {regs}")
    return name.strip(), (regs[0], regs[1], regs[2]), "Custom profile."


def level_shapes(imgsz: int, strides: Sequence[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx, stride in enumerate(strides):
        grid = int(imgsz) // int(stride)
        rows.append(
            {
                "level": f"P{idx + 3}",
                "stride": int(stride),
                "grid": grid,
                "anchors": grid * grid,
            }
        )
    return rows


def profile_cost(
    name: str,
    regmaxes: Sequence[int],
    note: str,
    levels: Sequence[Dict[str, Any]],
    nc: int,
    base: Dict[str, float],
) -> Dict[str, Any]:
    dfl_scalars = 0
    head_scalars = 0
    bbox_channels = []
    head_channels = []
    for regmax, level in zip(regmaxes, levels):
        anchors = int(level["anchors"])
        dfl_ch = 4 * int(regmax)
        out_ch = dfl_ch + int(nc)
        dfl_scalars += anchors * dfl_ch
        head_scalars += anchors * out_ch
        bbox_channels.append(dfl_ch)
        head_channels.append(out_ch)
    return {
        "profile": name,
        "p3_regmax": int(regmaxes[0]),
        "p4_regmax": int(regmaxes[1]),
        "p5_regmax": int(regmaxes[2]),
        "p3_bbox_channels": bbox_channels[0],
        "p4_bbox_channels": bbox_channels[1],
        "p5_bbox_channels": bbox_channels[2],
        "p3_head_channels": head_channels[0],
        "p4_head_channels": head_channels[1],
        "p5_head_channels": head_channels[2],
        "dfl_scalars": dfl_scalars,
        "head_scalars": head_scalars,
        "dfl_reduction_pct": (1.0 - dfl_scalars / base["dfl_scalars"]) * 100.0,
        "head_reduction_pct": (1.0 - head_scalars / base["head_scalars"]) * 100.0,
        "note": note,
    }


def build_rows(args: argparse.Namespace) -> Dict[str, Any]:
    strides = parse_ints(args.strides)
    if len(strides) != 3:
        raise ValueError("--strides must contain exactly 3 values for P3/P4/P5")
    levels = level_shapes(args.imgsz, strides)
    profiles = list(DEFAULT_PROFILES)
    profiles.extend(parse_profile(raw) for raw in args.profile)

    base_levels = levels
    base_dfl = sum(int(level["anchors"]) * 4 * 16 for level in base_levels)
    base_head = sum(int(level["anchors"]) * (4 * 16 + int(args.nc)) for level in base_levels)
    base = {"dfl_scalars": float(base_dfl), "head_scalars": float(base_head)}

    rows = [profile_cost(name, regs, note, levels, args.nc, base) for name, regs, note in profiles]
    rows = sorted(rows, key=lambda r: (float(r["dfl_reduction_pct"]), r["profile"]))
    return {
        "timestamp": time.strftime("%F %T"),
        "imgsz": args.imgsz,
        "nc": args.nc,
        "strides": strides,
        "levels": levels,
        "baseline": base,
        "rows": rows,
        "recommendation": {
            "primary": "pl_c_balanced_14_12_8",
            "speed_probe": "pl_d_speed_12_10_8",
            "accuracy_probe": "pl_a_conservative_16_12_8",
            "reason": "P3 dominates anchor count, so P3-safe profiles preserve accuracy but may not move latency enough; PL-C is the first meaningful balanced compression.",
        },
    }


def save_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fields = [
        "profile",
        "p3_regmax",
        "p4_regmax",
        "p5_regmax",
        "p3_bbox_channels",
        "p4_bbox_channels",
        "p5_bbox_channels",
        "p3_head_channels",
        "p4_head_channels",
        "p5_head_channels",
        "dfl_scalars",
        "head_scalars",
        "dfl_reduction_pct",
        "head_reduction_pct",
        "note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rec = report["recommendation"]
    lines = [
        "# D3 Per-Level RegMax Plan",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Objective",
        "",
        "Explore scale-aware DFL budget allocation for YOLO11n on Phytium CPU. Instead of compressing all detection levels with one global `reg_max`, assign independent DFL capacity to P3/P4/P5.",
        "",
        "## Key Observation",
        "",
        f"- Input size: `{report['imgsz']}`.",
        "- P3 owns most anchors, so keeping P3 at RegMax16 preserves small-object localization but gives limited output reduction.",
        "- A meaningful speed candidate must compress P3 moderately or pair P3-safe compression with another head/neck optimization.",
        "",
        "## Level Geometry",
        "",
        "| Level | Stride | Grid | Anchors |",
        "|---|---:|---:|---:|",
    ]
    for level in report["levels"]:
        lines.append(f"| {level['level']} | {level['stride']} | {level['grid']}x{level['grid']} | {level['anchors']} |")

    lines.extend(
        [
            "",
            "## Profile Cost Matrix",
            "",
            "| Profile | P3/P4/P5 RegMax | DFL reduction | Head-output reduction | Read |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in report["rows"]:
        regs = f"{row['p3_regmax']}/{row['p4_regmax']}/{row['p5_regmax']}"
        lines.append(
            f"| `{row['profile']}` | `{regs}` | {row['dfl_reduction_pct']:.2f}% | "
            f"{row['head_reduction_pct']:.2f}% | {row['note']} |"
        )

    lines.extend(
        [
            "",
            "## First-Round Experiment Decision",
            "",
            f"- Primary balanced candidate: `{rec['primary']}`.",
            f"- Speed stress candidate: `{rec['speed_probe']}`.",
            f"- Accuracy ceiling probe: `{rec['accuracy_probe']}`.",
            f"- Reason: {rec['reason']}",
            "",
            "## Execution Gates",
            "",
            "- Smoke gate: model builds, teacher weights partially/resampled load, dummy forward returns decoded shape `[B, 84, N]`, and level tensors have expected per-level channel counts.",
            "- Audit gate: top-k IoU should approach or exceed linear DRP12-B (`0.7973`) before any long training.",
            "- Training gate: only profiles that pass smoke and label-free audit enter train10k distill/fine-tune.",
            "- Phytium gate: final candidates must show repeated NCNN latency improvement, not only theoretical DFL output reduction.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_rows(args)
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_csv(Path(args.csv), report["rows"])
    write_md(Path(args.md), report)
    print(json.dumps({"status": "passed", "json": args.json, "csv": args.csv, "md": args.md}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

