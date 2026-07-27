from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3 layer-cost audit for model-structure optimization")
    parser.add_argument(
        "--extract-profile",
        action="append",
        default=[
            "p640:results/json/ncnn_extract_profile_yolo11n_640.json",
            "p576:results/json/ncnn_extract_profile_yolo11n_576.json",
        ],
        help="Profile spec name:path. Can be repeated.",
    )
    parser.add_argument(
        "--source-timer",
        action="append",
        default=[
            "p640:results/json/ncnn_source_timers_yolo11n_640.json",
            "p576:results/json/ncnn_source_timers_yolo11n_576.json",
        ],
        help="Optional source timer spec name:path. Can be repeated.",
    )
    parser.add_argument("--bottleneck-json", default="results/json/bottleneck_map.json")
    parser.add_argument("--baseline-json", default="results/json/d3_baseline_freeze.json")
    parser.add_argument("--json", default="results/json/d3_layer_cost_audit.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_layer_cost_audit_targets.csv")
    parser.add_argument("--md", default="docs/report/d3_model_anatomy_cost_audit.md")
    return parser.parse_args()


def parse_spec(raw: str) -> tuple[str, Path]:
    if ":" not in raw:
        raise ValueError(f"spec must be name:path: {raw}")
    name, path = raw.split(":", 1)
    return name, Path(path)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def top_extract_rows(profile: Dict[str, Any], n: int = 15) -> List[Dict[str, Any]]:
    rows = profile.get("rows", [])
    return sorted(rows, key=lambda r: fnum(r.get("approx_self_ms")), reverse=True)[:n]


def op_totals(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    totals: Dict[str, Dict[str, float]] = defaultdict(lambda: {"approx_self_ms": 0.0, "gmacs": 0.0, "weight_mb": 0.0, "layers": 0.0})
    for row in profile.get("rows", []):
        typ = str(row.get("layer_type", ""))
        item = totals[typ]
        item["approx_self_ms"] += fnum(row.get("approx_self_ms"))
        item["gmacs"] += fnum(row.get("estimated_gmacs"))
        item["weight_mb"] += fnum(row.get("weight_mb"))
        item["layers"] += 1
    out = [{"operator": k, **v} for k, v in totals.items()]
    return sorted(out, key=lambda r: r["approx_self_ms"], reverse=True)


def source_decision(timer: Dict[str, Any]) -> Dict[str, Any]:
    groups = {str(row.get("group")): row for row in timer.get("groups", [])}
    def share(*names: str) -> float:
        return sum(fnum(groups.get(name, {}).get("share")) for name in names)

    return {
        "bench_mean_ms": fnum(timer.get("bench", {}).get("mean_ms")),
        "layout_share": share("convert_packing", "concat", "slice", "split"),
        "conv_share": share("conv", "depthwise_conv"),
        "swish_share": share("swish"),
        "top_groups": sorted(timer.get("groups", []), key=lambda r: fnum(r.get("share")), reverse=True)[:8],
    }


def classify_target(row: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    typ = str(row.get("layer_type", ""))
    name = str(row.get("layer_name", ""))
    approx = fnum(row.get("approx_self_ms"))
    gmacs = fnum(row.get("estimated_gmacs"))
    shape = f"{row.get('out_w')}x{row.get('out_h')}x{row.get('out_c')}"

    if typ in {"Convolution", "ConvolutionDepthWise"}:
        target = "structured_slimming"
        rationale = "High-cost convolution layer; reduce channels with measured latency target and distillation recovery."
    elif typ == "Swish":
        target = "activation_or_block_replacement"
        rationale = "Activation cost indicates potential for block replacement or fused inference path, but D1/D2 suggest model-level changes are preferred."
    elif typ in {"MatMul", "Softmax"}:
        target = "c2psa_lite_or_attention_retrain"
        rationale = "Attention-like operator; no-training ablation failed, so only trained replacement is valid."
    elif typ in {"Concat", "Slice", "Split", "Permute", "Reshape"}:
        target = "layout_aware_head_neck_redesign"
        rationale = "Layout/memory movement cost; prefer neck/head redesign over another standalone memory-copy optimization."
    else:
        target = "secondary"
        rationale = "Not a primary D3 model-structure target unless repeated across profiles."

    priority = "high" if approx >= 1.0 or gmacs >= 0.20 else "medium" if approx >= 0.30 or gmacs >= 0.05 else "low"
    if source.get("layout_share", 0.0) >= 0.10 and target == "layout_aware_head_neck_redesign":
        priority = "high"
    if source.get("conv_share", 0.0) >= 0.20 and target == "structured_slimming":
        priority = "high"
    return {
        "layer": name,
        "layer_type": typ,
        "shape": shape,
        "approx_self_ms": approx,
        "estimated_gmacs": gmacs,
        "weight_mb": fnum(row.get("weight_mb")),
        "target": target,
        "priority": priority,
        "rationale": rationale,
    }


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    profiles: Dict[str, Dict[str, Any]] = {}
    for spec in args.extract_profile:
        name, path = parse_spec(spec)
        data = load_json(path)
        profiles[name] = {"path": str(path), "data": data, "top_rows": top_extract_rows(data), "op_totals": op_totals(data)}

    source_timers: Dict[str, Dict[str, Any]] = {}
    for spec in args.source_timer:
        name, path = parse_spec(spec)
        data = load_json(path)
        if data:
            source_timers[name] = {"path": str(path), "data": data, "decision": source_decision(data)}

    targets: List[Dict[str, Any]] = []
    for name, profile in profiles.items():
        source = source_timers.get(name, {}).get("decision", {})
        for rank, row in enumerate(profile["top_rows"], 1):
            target = classify_target(row, source)
            target.update({"profile": name, "rank": rank})
            targets.append(target)

    baseline = load_json(Path(args.baseline_json))
    bottleneck = load_json(Path(args.bottleneck_json))
    return {
        "timestamp": time.strftime("%F %T"),
        "profiles": profiles,
        "source_timers": source_timers,
        "targets": targets,
        "baseline_path": args.baseline_json,
        "baseline_rows": baseline.get("rows", []),
        "bottleneck_path": args.bottleneck_json,
        "bottleneck_targets_available": len(bottleneck.get("targets", [])) if isinstance(bottleneck.get("targets"), list) else 0,
        "decision": decide_next_branch(targets, source_timers),
    }


def decide_next_branch(targets: Sequence[Dict[str, Any]], source_timers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    high = [t for t in targets if t.get("priority") == "high"]
    by_kind: Dict[str, int] = defaultdict(int)
    for item in high:
        by_kind[str(item.get("target"))] += 1

    p640 = source_timers.get("p640", {}).get("decision", {})
    p576 = source_timers.get("p576", {}).get("decision", {})
    avg_conv = (fnum(p640.get("conv_share")) + fnum(p576.get("conv_share"))) / 2.0
    avg_layout = (fnum(p640.get("layout_share")) + fnum(p576.get("layout_share"))) / 2.0

    primary = "structured_slimming_distillation"
    reason = "High-cost convolution dominates or appears repeatedly in top extract rows."
    if avg_conv >= 0.50 and avg_layout >= 0.10:
        primary = "dual_branch_slimming_plus_head_layout"
        reason = "Conv/DW is still the largest source-timer group, while layout movement is high enough to justify a separate head/neck redesign branch."
    elif avg_layout >= 0.20 and by_kind.get("layout_aware_head_neck_redesign", 0) > by_kind.get("structured_slimming", 0):
        primary = "layout_aware_head_neck_redesign"
        reason = "Layout/memory movement share is high enough to justify neck/head redesign."
    if by_kind.get("c2psa_lite_or_attention_retrain", 0) >= 2:
        primary = "trained_c2psa_lite_backup"
        reason = "Attention-like operators appear repeatedly, but prior no-training ablation makes this a backup unless speed potential is high."

    return {
        "primary_branch": primary,
        "reason": reason,
        "high_priority_counts": dict(by_kind),
        "avg_conv_share": avg_conv,
        "avg_layout_share": avg_layout,
    }


def write_csv(path: Path, targets: Sequence[Dict[str, Any]]) -> None:
    fields = [
        "profile",
        "rank",
        "priority",
        "target",
        "layer",
        "layer_type",
        "shape",
        "approx_self_ms",
        "estimated_gmacs",
        "weight_mb",
        "rationale",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(targets)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any], args: argparse.Namespace) -> None:
    decision = report["decision"]
    lines = [
        "# D3 Model Anatomy and Cost Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Primary next branch: `{decision['primary_branch']}`.",
        f"- Reason: {decision['reason']}",
        f"- Average Conv/DW source share: {decision['avg_conv_share'] * 100:.2f}%.",
        f"- Average layout source share: {decision['avg_layout_share'] * 100:.2f}%.",
        "",
        "## Source Timer Summary",
        "",
        "| Profile | Bench ms | Conv/DW share | Layout share | Swish share | Top groups |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, timer in sorted(report["source_timers"].items()):
        d = timer["decision"]
        top = ", ".join(f"{g.get('group')} {fnum(g.get('share')) * 100:.1f}%" for g in d.get("top_groups", [])[:4])
        lines.append(
            f"| {name} | {fmt(d.get('bench_mean_ms'))} | {d.get('conv_share', 0.0) * 100:.2f}% | "
            f"{d.get('layout_share', 0.0) * 100:.2f}% | {d.get('swish_share', 0.0) * 100:.2f}% | {top} |"
        )

    lines.extend(["", "## Extract-Profile Top Targets", "", "| Profile | Rank | Priority | Target | Layer | Type | Shape | Self ms | GMACs | Rationale |", "|---|---:|---|---|---|---|---|---:|---:|---|"])
    for target in sorted(report["targets"], key=lambda r: (str(r.get("profile")), int(r.get("rank", 0))))[:40]:
        lines.append(
            f"| {target['profile']} | {target['rank']} | `{target['priority']}` | `{target['target']}` | "
            f"`{target['layer']}` | {target['layer_type']} | {target['shape']} | "
            f"{fmt(target['approx_self_ms'])} | {fmt(target['estimated_gmacs'])} | {target['rationale']} |"
        )

    lines.extend(
        [
            "",
            "## D3 Plan Adjustment",
            "",
            "- Keep `DFL-light/reg_max` as a high-novelty branch, but do not train it first unless head/tail layers show clear latency concentration.",
            "- Prioritize `CPU-aware structured slimming + distillation` if Conv/DW remains the largest measured source group.",
            "- Treat `C2PSA-lite` as backup because prior no-training attention ablation did not pass speed/smoke gates.",
            "- Any trained model candidate must beat the frozen 576 profile, not only the 640 profile.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{args.json}`",
            f"- CSV: `{args.csv}`",
            f"- Baseline freeze: `{args.baseline_json}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    serializable = {
        "timestamp": report["timestamp"],
        "targets": report["targets"],
        "decision": report["decision"],
        "baseline_path": report["baseline_path"],
        "baseline_rows": report["baseline_rows"],
        "bottleneck_path": report["bottleneck_path"],
        "bottleneck_targets_available": report["bottleneck_targets_available"],
        "profile_paths": {name: item["path"] for name, item in report["profiles"].items()},
        "source_timer_paths": {name: item["path"] for name, item in report["source_timers"].items()},
        "source_timer_decisions": {name: item["decision"] for name, item in report["source_timers"].items()},
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["targets"])
    write_md(Path(args.md), report, args)
    print(f"d3 layer audit json: {args.json}")
    print(f"d3 layer audit csv: {args.csv}")
    print(f"d3 layer audit md: {args.md}")
    print(f"primary branch: {report['decision']['primary_branch']}")


if __name__ == "__main__":
    main()

