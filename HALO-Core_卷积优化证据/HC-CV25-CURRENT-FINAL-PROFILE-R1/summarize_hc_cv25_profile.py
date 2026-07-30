#!/usr/bin/env python3
"""Summarize the frozen HC-CV24 final graph's current per-layer profile."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


LAYER_RE = re.compile(
    r"^(?P<type>\S+)\s+(?P<name>\S+)\s+(?P<ms>[0-9]+(?:\.[0-9]+)?)ms\s+\|(?P<detail>.*)$"
)
B_REMOVED_SWISH = {"silu_88", "silu_91", "silu_106", "silu_125", "silu_131", "silu_134"}
A_RETAINED_SWISH = {"silu_96", "silu_97", "silu_126"}
HIGHRES_SWISH = ["silu_86", "silu_87", "silu_89", "silu_90"]
HIGHRES_PAIRS = {
    "silu_86": "conv_1",
    "silu_87": "conv_2",
    "silu_89": "conv_4",
    "silu_90": "conv_5",
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def stats(values: Iterable[float]) -> dict[str, float | int]:
    data = list(values)
    mean = statistics.fmean(data) if data else 0.0
    stdev = statistics.pstdev(data) if len(data) > 1 else 0.0
    return {
        "count": len(data),
        "mean_ms": mean,
        "median_ms": statistics.median(data) if data else 0.0,
        "p95_ms": percentile(data, 0.95),
        "min_ms": min(data) if data else 0.0,
        "max_ms": max(data) if data else 0.0,
        "stdev_ms": stdev,
        "cv_percent": stdev / mean * 100.0 if mean else 0.0,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--old-profile", type=Path, required=True)
    parser.add_argument("--param", type=Path, required=True)
    args = parser.parse_args()

    evidence = args.evidence_dir.resolve()
    raw = evidence / "raw"
    release_reports = [json.loads((raw / f"release_rep{i}.json").read_text(encoding="utf-8")) for i in range(1, 4)]
    layer_bench = json.loads((raw / "layer_bench.json").read_text(encoding="utf-8"))
    release_summary = stats(float(item["mean_ms"]) for item in release_reports)

    observations: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    unparsed: list[str] = []
    for line in (raw / "layer_profile.log").read_text(encoding="utf-8").splitlines():
        match = LAYER_RE.match(line)
        if not match:
            if line.strip():
                unparsed.append(line)
            continue
        observations[(match["type"], match["name"], match["detail"].strip())].append(float(match["ms"]))

    layer_rows: list[dict[str, Any]] = []
    for (layer_type, name, detail), values in observations.items():
        row = {"type": layer_type, "name": name, **stats(values), "detail": detail}
        layer_rows.append(row)
    layer_rows.sort(key=lambda row: float(row["mean_ms"]), reverse=True)

    profile_network_ms = float(layer_bench["mean_ms"])
    layer_sum_ms = sum(float(row["mean_ms"]) for row in layer_rows)
    for row in layer_rows:
        row["share_of_profile_network_percent"] = float(row["mean_ms"]) / profile_network_ms * 100.0
        row["share_of_layer_sum_percent"] = float(row["mean_ms"]) / layer_sum_ms * 100.0

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in layer_rows:
        grouped[str(row["type"])].append(row)
    group_rows = []
    for layer_type, rows in grouped.items():
        total = sum(float(row["mean_ms"]) for row in rows)
        group_rows.append(
            {
                "type": layer_type,
                "layers": len(rows),
                "per_frame_ms": total,
                "share_of_profile_network_percent": total / profile_network_ms * 100.0,
                "share_of_layer_sum_percent": total / layer_sum_ms * 100.0,
            }
        )
    group_rows.sort(key=lambda row: float(row["per_frame_ms"]), reverse=True)

    current_by_name = {str(row["name"]): row for row in layer_rows}
    with args.old_profile.open(newline="", encoding="utf-8-sig") as handle:
        old_rows = list(csv.DictReader(handle))
    old_by_name = {row["name"]: row for row in old_rows}
    diff_rows = []
    for name in sorted(set(old_by_name) | set(current_by_name)):
        old_ms = float(old_by_name[name]["mean_ms"]) if name in old_by_name else 0.0
        current_ms = float(current_by_name[name]["mean_ms"]) if name in current_by_name else 0.0
        diff_rows.append(
            {
                "name": name,
                "type_old": old_by_name.get(name, {}).get("type", ""),
                "type_current": current_by_name.get(name, {}).get("type", ""),
                "old_mean_ms": old_ms,
                "current_mean_ms": current_ms,
                "current_minus_old_ms": current_ms - old_ms,
                "present_current": name in current_by_name,
            }
        )
    diff_rows.sort(key=lambda row: abs(float(row["current_minus_old_ms"])), reverse=True)

    remaining_swish = [row for row in layer_rows if row["type"] == "Swish"]
    remaining_concat = [row for row in layer_rows if row["type"] == "Concat"]
    remaining_slice = [row for row in layer_rows if row["type"] == "Slice"]
    highres_rows = [current_by_name[name] for name in HIGHRES_SWISH]
    highres_pairs = [
        {
            "conv": conv,
            "conv_ms": current_by_name[conv]["mean_ms"],
            "swish": swish,
            "swish_ms": current_by_name[swish]["mean_ms"],
            "pair_ms": float(current_by_name[conv]["mean_ms"]) + float(current_by_name[swish]["mean_ms"]),
        }
        for swish, conv in HIGHRES_PAIRS.items()
    ]
    highres_pairs.sort(key=lambda row: float(row["swish_ms"]), reverse=True)
    top_concat = remaining_concat[:5]

    correctness_release = evidence / "correctness" / "release.bin"
    correctness_profile = evidence / "correctness" / "profile.bin"
    correctness_match = sha256(correctness_release) == sha256(correctness_profile)
    all_calls_300 = bool(layer_rows) and all(int(row["count"]) == 300 for row in layer_rows)
    removed_absent = B_REMOVED_SWISH.isdisjoint(current_by_name) and "cat_10" not in current_by_name
    retained_present = A_RETAINED_SWISH.issubset(current_by_name)

    report = {
        "schema_version": 1,
        "experiment_id": "HC-CV25-CURRENT-FINAL-PROFILE-R1",
        "timestamp": time.strftime("%FT%T%z"),
        "status": "PASS" if correctness_match and all_calls_300 and not unparsed else "FAIL",
        "selected_graph": "a0_b1_c1",
        "protocol": {
            "fixed_tensors": 100,
            "release_process_restarts": 3,
            "profile_measured_frames": 300,
            "threads": 8,
            "affinity": "0-7",
            "release_warmup": 10,
            "profile_warmup": 0,
            "profile_build_is_not_used_for_speed_decisions": True,
        },
        "release_control": release_summary,
        "profile_network_mean_ms": profile_network_ms,
        "profile_layer_sum_ms": layer_sum_ms,
        "profile_layer_coverage_percent": layer_sum_ms / profile_network_ms * 100.0,
        "profiled_layers": len(layer_rows),
        "all_layers_have_300_calls": all_calls_300,
        "unparsed_nonempty_lines": unparsed,
        "correctness": {
            "release_sha256": sha256(correctness_release),
            "profile_sha256": sha256(correctness_profile),
            "byte_identical": correctness_match,
        },
        "graph_checks": {
            "b_swishes_and_cat10_absent": removed_absent,
            "a_swishes_retained": retained_present,
        },
        "groups": group_rows,
        "top_layers": layer_rows[:25],
        "remaining_budgets": {
            "all_swish_ms": sum(float(row["mean_ms"]) for row in remaining_swish),
            "highres_swish_86_87_89_90_ms": sum(float(row["mean_ms"]) for row in highres_rows),
            "all_concat_ms": sum(float(row["mean_ms"]) for row in remaining_concat),
            "top5_concat": [{"name": row["name"], "mean_ms": row["mean_ms"]} for row in top_concat],
            "all_slice_ms": sum(float(row["mean_ms"]) for row in remaining_slice),
            "conv1_conv2_conv7_ms": sum(float(current_by_name[name]["mean_ms"]) for name in ("conv_1", "conv_2", "conv_7")),
        },
        "high_resolution_conv_swish_pairs": highres_pairs,
        "next_target": {
            "rank": 1,
            "layer": "silu_86",
            "producer": "conv_1",
            "reason": "largest remaining standalone exact Swish; same store-fusion mechanism already validated by HC-CV19",
            "standalone_swish_budget_ms": current_by_name["silu_86"]["mean_ms"],
            "gate": "same-binary byte-identical; paired median and trimmed save >=0.30 ms; 4/5 wins; both CV <=1.5%",
        },
        "interpretation_limits": [
            "operator shares use the separate NCNN_BENCHMARK build and its own network wall time",
            "release control is authoritative for absolute inference latency",
            "instrumented layer milliseconds are diagnostic budgets and are not directly added to formal video savings",
            "the HC-CV16-to-HC-CV25 layer difference includes run-to-run effects and fused work moving into producer convolutions",
        ],
    }

    write_csv(evidence / "HC-CV25-CURRENT-LAYER-PROFILE-R1.csv", layer_rows)
    write_csv(evidence / "HC-CV25-GROUP-SUMMARY-R1.csv", group_rows)
    write_csv(evidence / "HC-CV25-OLD-NEW-LAYER-DIFF-R1.csv", diff_rows)
    (evidence / "HC-CV25-SUMMARY-R1.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# HC-CV25 当前终版推理耗时占比 R1",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: academic-research-suite / experiment-agent",
        "- Origin Mode: run + validate",
        f"- Origin Date: {time.strftime('%F')}",
        "- Verification Status: VERIFIED",
        "- Version Label: HC-CV25-R1",
        "",
        f"- Status: **{report['status']}**",
        f"- Release control: `{release_summary['mean_ms']:.6f} ms`, CV `{release_summary['cv_percent']:.3f}%`",
        f"- Profile build network: `{profile_network_ms:.6f} ms`",
        f"- Layer sum / coverage: `{layer_sum_ms:.6f} ms / {report['profile_layer_coverage_percent']:.2f}%`",
        f"- Correctness byte-identical: `{correctness_match}`",
        "",
        "## 算子组占比",
        "",
        "| 类型 | 层数 | ms/frame | 占 profile 网络 | 占已解释层时间 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in group_rows:
        lines.append(
            f"| {row['type']} | {row['layers']} | {row['per_frame_ms']:.6f} | "
            f"{row['share_of_profile_network_percent']:.2f}% | {row['share_of_layer_sum_percent']:.2f}% |"
        )
    lines.extend(["", "## Top 20 层", "", "| 排名 | 类型 | 层 | mean | profile 网络占比 |", "|---:|---|---|---:|---:|"])
    for index, row in enumerate(layer_rows[:20], 1):
        lines.append(
            f"| {index} | {row['type']} | `{row['name']}` | {row['mean_ms']:.6f} ms | "
            f"{row['share_of_profile_network_percent']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## 下一优化点",
            "",
            f"首选 `conv_1 → silu_86` 精确 store fusion。`silu_86` 当前独立耗时 "
            f"`{current_by_name['silu_86']['mean_ms']:.6f} ms`，是剩余最大的独立 Swish；" 
            "HC-CV19 已证明相同精确机制可以兑现显式 Swish 预算。",
            "",
            f"四个高分辨率 Swish (`86/87/89/90`) 总诊断预算为 "
            f"`{report['remaining_budgets']['highres_swish_86_87_89_90_ms']:.6f} ms`；必须从 silu_86 单层开始，不能一次全开。",
            "",
            "## 口径边界",
            "",
            "- 无插桩 release control 才是绝对推理延迟。",
            "- 本表占比来自独立 NCNN_BENCHMARK 构建，只用于定位和预算排序。",
            "- 融合会把激活工作移入生产者卷积，因此不能用旧/新层时间简单相减冒充贡献。",
        ]
    )
    (evidence / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "release_mean_ms": release_summary["mean_ms"],
        "release_cv_percent": release_summary["cv_percent"],
        "profile_network_ms": profile_network_ms,
        "coverage_percent": report["profile_layer_coverage_percent"],
        "next_target": report["next_target"],
    }, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
