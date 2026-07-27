from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 640/576 profiled NCNN source timer runs")
    parser.add_argument("--profile", action="append", required=True, help="name:path_to_summary_json")
    parser.add_argument("--json", default="results/json/ncnn_source_timer_matrix_summary.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_source_timer_matrix.csv")
    parser.add_argument("--md", default="docs/report/ncnn_source_optimization_decision.md")
    return parser.parse_args()


def parse_profile_spec(spec: str) -> tuple[str, Path]:
    if ":" not in spec:
        raise ValueError(f"profile spec must be name:path: {spec}")
    name, path = spec.split(":", 1)
    return name, Path(path)


def load_profile(name: str, path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    group_by_name = {row["group"]: row for row in data.get("groups", [])}
    total_ms = sum(float(row.get("total_ms", 0.0) or 0.0) for row in data.get("groups", []))
    return {
        "name": name,
        "path": str(path),
        "bench_mean_ms": float(data.get("bench", {}).get("mean_ms", 0.0) or 0.0),
        "groups": data.get("groups", []),
        "group_by_name": group_by_name,
        "total_profiled_ms": total_ms,
        "top_rows": sorted(data.get("rows", []), key=lambda r: float(r.get("total_ms", 0.0) or 0.0), reverse=True)[:10],
    }


def decision_for_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    groups = profile["group_by_name"]
    def share(name: str) -> float:
        return float(groups.get(name, {}).get("share", 0.0) or 0.0)

    layout_share = share("convert_packing") + share("concat") + share("slice") + share("split")
    swish_share = share("swish")
    conv_share = share("conv") + share("depthwise_conv")

    if layout_share >= 0.10:
        primary = "layout_repacking_or_tail_decode"
    elif swish_share >= 0.05:
        primary = "exact_conv_swish_fusion"
    elif conv_share >= 0.20:
        primary = "shape_specific_conv_kernel"
    else:
        primary = "no_single_dominant_source_target"

    return {
        "profile": profile["name"],
        "layout_share": layout_share,
        "swish_share": swish_share,
        "conv_share": conv_share,
        "primary_next_branch": primary,
    }


def write_csv(path: Path, profiles: List[Dict[str, Any]], decisions: List[Dict[str, Any]]) -> None:
    fields = [
        "profile",
        "bench_mean_ms",
        "total_profiled_ms",
        "group",
        "calls",
        "shapes",
        "total_ms",
        "share",
        "max_ms",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for profile in profiles:
            for group in profile["groups"]:
                writer.writerow(
                    {
                        "profile": profile["name"],
                        "bench_mean_ms": profile["bench_mean_ms"],
                        "total_profiled_ms": profile["total_profiled_ms"],
                        **group,
                    }
                )


def write_md(path: Path, profiles: List[Dict[str, Any]], decisions: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# NCNN Source Optimization Decision",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        "This report summarizes true source-level timers from the private profiled NCNN build.",
        "It supersedes the previous cumulative-extract heuristic for deciding the next implementation branch.",
        "",
        "## Profile Decisions",
        "",
        "| Profile | Bench mean ms | Layout share | Swish share | Conv/DW share | Primary next branch |",
        "|---|---:|---:|---:|---:|---|",
    ]
    decisions_by_name = {d["profile"]: d for d in decisions}
    for profile in profiles:
        d = decisions_by_name[profile["name"]]
        lines.append(
            f"| {profile['name']} | {profile['bench_mean_ms']:.4f} | "
            f"{d['layout_share'] * 100:.2f}% | {d['swish_share'] * 100:.2f}% | "
            f"{d['conv_share'] * 100:.2f}% | `{d['primary_next_branch']}` |"
        )
    lines.extend(["", "## Group Totals", ""])
    for profile in profiles:
        lines.extend(
            [
                f"### {profile['name']}",
                "",
                "| Group | Calls | Shapes | Total ms | Share | Max single call ms |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in profile["groups"]:
            lines.append(
                f"| {row['group']} | {row['calls']} | {row['shapes']} | {row['total_ms']:.4f} | "
                f"{row['share'] * 100:.2f}% | {row['max_ms']:.4f} |"
            )
        lines.append("")
    lines.extend(["## Top Raw Timer Rows", ""])
    for profile in profiles:
        lines.extend(
            [
                f"### {profile['name']}",
                "",
                "| Rank | Group | Tag | Shape | Elempack | Target pack | Calls | Total ms | Mean us |",
                "|---:|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for idx, row in enumerate(profile["top_rows"], 1):
            lines.append(
                f"| {idx} | {row.get('group')} | `{row.get('tag')}` | {row.get('shape')} | "
                f"{row.get('elempack')} | {row.get('target_elempack')} | {row.get('calls')} | "
                f"{float(row.get('total_ms', 0.0)):.4f} | {float(row.get('mean_us', 0.0)):.2f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Decision Rules",
            "",
            "- If layout share is at least 10%, prioritize repacking elimination or YOLO tail decode fusion.",
            "- If Swish share is at least 5%, prioritize exact Conv+Swish fusion.",
            "- If Conv/DW share is at least 20% and concentrated in few shapes, prioritize shape-specific kernels.",
            "- A candidate still needs tensor consistency, COCO subset gate, and native tensor E2E speed gate before promotion.",
            "",
            "## Artifacts",
            "",
            f"- Summary JSON: `{args.json}`",
            f"- Matrix CSV: `{args.csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    profiles = [load_profile(*parse_profile_spec(spec)) for spec in args.profile]
    decisions = [decision_for_profile(profile) for profile in profiles]
    report = {
        "timestamp": time.strftime("%F %T"),
        "profiles": [
            {k: v for k, v in profile.items() if k not in {"group_by_name"}}
            for profile in profiles
        ],
        "decisions": decisions,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), profiles, decisions)
    write_md(Path(args.md), profiles, decisions, args)
    print(f"source timer matrix json: {args.json}")
    print(f"source timer matrix csv: {args.csv}")
    print(f"source timer matrix md: {args.md}")


if __name__ == "__main__":
    main()

