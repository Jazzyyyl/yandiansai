from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ncnn_param_profile import int_param, parse_slice_sizes, read_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build next-round bottleneck and innovation target map.")
    parser.add_argument(
        "--profile",
        action="append",
        default=[
            "p640=models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param:640",
            "p576=models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model/model.ncnn.param:576",
        ],
        help="Profile spec name=param_path:input_size. Can be repeated.",
    )
    parser.add_argument("--final-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--json", default="results/json/bottleneck_map.json")
    parser.add_argument("--csv", default="results/raw_csv/bottleneck_map_targets.csv")
    parser.add_argument("--md", default="docs/report/bottleneck_map.md")
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def parse_profile(raw: str) -> Dict[str, Any]:
    if "=" not in raw:
        raise ValueError(f"profile spec must contain '=': {raw}")
    name, rest = raw.split("=", 1)
    parts = rest.rsplit(":", 1)
    if len(parts) != 2:
        raise ValueError(f"profile spec must be name=param_path:input_size: {raw}")
    return {"name": name, "param": parts[0], "input_size": int(parts[1])}


def conv_output_shape(shape: Tuple[int, int, int], params: Dict[str, str]) -> Tuple[int, int, int]:
    w, h, _ = shape
    out_c = int_param(params, "0")
    k_w = int_param(params, "1", 1)
    k_h = int_param(params, "11", k_w)
    dilation_w = int_param(params, "2", 1)
    dilation_h = int_param(params, "12", dilation_w)
    stride_w = int_param(params, "3", 1)
    stride_h = int_param(params, "13", stride_w)
    pad_w = int_param(params, "4", 0)
    pad_h = int_param(params, "14", pad_w)
    out_w = math.floor((w + 2 * pad_w - dilation_w * (k_w - 1) - 1) / stride_w + 1)
    out_h = math.floor((h + 2 * pad_h - dilation_h * (k_h - 1) - 1) / stride_h + 1)
    return max(1, out_w), max(1, out_h), out_c


def estimate_detailed(layers: Sequence[Dict[str, Any]], input_size: int) -> List[Dict[str, Any]]:
    shapes: Dict[str, Tuple[int, int, int]] = {}
    rows: List[Dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        layer_type = layer["type"]
        params = layer["params"]
        bottoms = layer["bottoms"]
        tops = layer["tops"]
        in_shape = shapes.get(bottoms[0]) if bottoms else None
        out_shapes: List[Tuple[int, int, int]] = []
        macs = 0
        note = ""
        kernel = int_param(params, "1", 1)
        stride = int_param(params, "3", 1)
        pad = int_param(params, "4", 0)
        groups = int_param(params, "7", 1) if layer_type == "ConvolutionDepthWise" else 1
        weight_count = int_param(params, "6")

        if layer_type == "Input":
            out_shapes = [(input_size, input_size, 3)]
        elif layer_type in {"Convolution", "ConvolutionDepthWise"} and in_shape:
            out_shape = conv_output_shape(in_shape, params)
            out_shapes = [out_shape]
            k_w = int_param(params, "1", 1)
            k_h = int_param(params, "11", k_w)
            macs = out_shape[0] * out_shape[1] * out_shape[2] * k_w * k_h * max(1, in_shape[2] // groups)
        elif layer_type == "Slice" and in_shape:
            sizes = parse_slice_sizes(params)
            axis = int_param(params, "1", 0)
            if axis == 0 and sizes and len(sizes) == len(tops):
                out_shapes = [(in_shape[0], in_shape[1], c) for c in sizes]
            else:
                out_shapes = [in_shape for _ in tops]
                note = "slice shape approximated"
        elif layer_type == "Concat" and bottoms:
            bottom_shapes = [shapes[b] for b in bottoms if b in shapes]
            axis = int_param(params, "0", 0)
            if bottom_shapes and len(bottom_shapes) == len(bottoms) and axis == 0:
                out_shapes = [(bottom_shapes[0][0], bottom_shapes[0][1], sum(s[2] for s in bottom_shapes))]
            elif bottom_shapes:
                out_shapes = [bottom_shapes[0]]
                note = "concat shape approximated"
        elif layer_type == "Pooling" and in_shape:
            k_w = int_param(params, "1", 1)
            k_h = int_param(params, "11", k_w)
            stride_w = int_param(params, "2", 1)
            stride_h = int_param(params, "12", stride_w)
            pad_w = int_param(params, "3", 0)
            pad_h = int_param(params, "13", pad_w)
            out_w = math.floor((in_shape[0] + 2 * pad_w - k_w) / stride_w + 1)
            out_h = math.floor((in_shape[1] + 2 * pad_h - k_h) / stride_h + 1)
            out_shapes = [(max(1, out_w), max(1, out_h), in_shape[2])]
        elif layer_type in {"Swish", "Sigmoid", "Split", "BinaryOp", "Softmax", "MatMul", "Reshape", "Permute", "Interp"} and in_shape:
            out_shapes = [in_shape for _ in tops]
            if layer_type in {"MatMul", "Softmax", "Reshape", "Permute", "Interp"}:
                note = "shape propagated approximately"
        else:
            if in_shape:
                out_shapes = [in_shape for _ in tops]
                note = "shape propagated approximately"

        for top, shape in zip(tops, out_shapes):
            shapes[top] = shape

        out_shape = out_shapes[0] if out_shapes else ("", "", "")
        row = {
            "index": idx,
            "type": layer_type,
            "name": layer["name"],
            "bottoms": ",".join(bottoms),
            "tops": ",".join(tops),
            "in_w": in_shape[0] if in_shape else "",
            "in_h": in_shape[1] if in_shape else "",
            "in_c": in_shape[2] if in_shape else "",
            "out_w": out_shape[0],
            "out_h": out_shape[1],
            "out_c": out_shape[2],
            "kernel": kernel,
            "stride": stride,
            "pad": pad,
            "groups": groups,
            "weight_count": weight_count,
            "weight_mb": weight_count * 4 / (1024 * 1024),
            "estimated_macs": macs,
            "estimated_gmacs": macs / 1e9,
            "note": note,
        }
        rows.append(row)
    return rows


def consumer_counts(layers: Sequence[Dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for layer in layers:
        for bottom in layer["bottoms"]:
            counts[bottom] += 1
    return counts


def safe_conv_swish_pairs(layers: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts = consumer_counts(layers)
    pairs: List[Dict[str, Any]] = []
    for idx in range(len(layers) - 1):
        conv = layers[idx]
        swish = layers[idx + 1]
        if conv["type"] != "Convolution" or swish["type"] != "Swish":
            continue
        if len(conv["tops"]) != 1 or len(swish["bottoms"]) != 1 or len(swish["tops"]) != 1:
            continue
        conv_top = conv["tops"][0]
        if swish["bottoms"][0] != conv_top or counts[conv_top] != 1:
            continue
        pair = dict(rows[idx])
        pair.update({"swish_name": swish["name"], "swish_index": idx + 1})
        pairs.append(pair)
    return sorted(pairs, key=lambda r: float(r["estimated_gmacs"] or 0.0), reverse=True)


def read_final_metrics(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics: Dict[str, Dict[str, Any]] = {}
    for item in data.get("profiles", []):
        route = str(item.get("route", ""))
        if "576" in route:
            metrics["p576"] = item
        elif "640" in route:
            metrics["p640"] = item
        metrics[str(item.get("name", ""))] = item
    return metrics


def summarize_profile(spec: Dict[str, Any], final_metrics: Dict[str, Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    param_path = Path(spec["param"])
    if not param_path.exists():
        return {"name": spec["name"], "param": spec["param"], "input_size": spec["input_size"], "status": "missing"}
    layers = read_layers(param_path)
    rows = estimate_detailed(layers, spec["input_size"])
    by_type: Dict[str, Dict[str, float]] = defaultdict(lambda: {"layers": 0, "gmacs": 0.0, "weight_mb": 0.0})
    for row in rows:
        item = by_type[str(row["type"])]
        item["layers"] += 1
        item["gmacs"] += float(row["estimated_gmacs"] or 0.0)
        item["weight_mb"] += float(row["weight_mb"] or 0.0)
    conv_rows = [r for r in rows if r["type"] == "Convolution"]
    top_conv = sorted(conv_rows, key=lambda r: float(r["estimated_gmacs"] or 0.0), reverse=True)[:top_k]
    pairs = safe_conv_swish_pairs(layers, rows)[:top_k]
    structure = [r for r in rows if r["type"] in {"MatMul", "Softmax"}]
    total_gmacs = sum(float(r["estimated_gmacs"] or 0.0) for r in rows)
    total_weight = sum(float(r["weight_mb"] or 0.0) for r in rows)
    metrics = final_metrics.get(spec["name"], {})
    return {
        "name": spec["name"],
        "param": spec["param"],
        "input_size": spec["input_size"],
        "status": "measured",
        "metrics": {
            "map50": metrics.get("map50"),
            "map5095": metrics.get("map5095"),
            "native_total_ms": metrics.get("native_total_ms"),
            "native_fps": metrics.get("native_fps"),
        },
        "operator_mix": dict(sorted(by_type.items())),
        "total_gmacs": total_gmacs,
        "total_weight_mb": total_weight,
        "conv_gmacs": sum(float(r["estimated_gmacs"] or 0.0) for r in conv_rows),
        "conv_layers": len(conv_rows),
        "swish_layers": sum(1 for r in rows if r["type"] == "Swish"),
        "safe_conv_swish_pairs": len(safe_conv_swish_pairs(layers, rows)),
        "top_conv": top_conv,
        "fastsilu_targets": pairs,
        "structure_targets": structure,
        "rows": rows,
    }


def build_targets(profiles: Sequence[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    targets: List[Dict[str, Any]] = []
    for profile in profiles:
        if profile.get("status") != "measured":
            continue
        for rank, row in enumerate(profile["fastsilu_targets"][:top_k], 1):
            targets.append(
                {
                    "profile": profile["name"],
                    "rank": rank,
                    "target_type": "fastsilu",
                    "layer": row["name"],
                    "paired_layer": row["swish_name"],
                    "shape": f"{row['in_w']}x{row['in_h']}x{row['in_c']}->{row['out_w']}x{row['out_h']}x{row['out_c']}",
                    "kernel": row["kernel"],
                    "stride": row["stride"],
                    "gmacs": row["estimated_gmacs"],
                    "priority": "high" if rank <= 8 else "medium",
                    "rationale": "safe Conv->Swish pair ranked by MACs; candidate for distribution-aware FastSiLU.",
                }
            )
        for rank, row in enumerate(profile["top_conv"][: min(8, top_k)], 1):
            targets.append(
                {
                    "profile": profile["name"],
                    "rank": rank,
                    "target_type": "int8_viability",
                    "layer": row["name"],
                    "paired_layer": "",
                    "shape": f"{row['in_w']}x{row['in_h']}x{row['in_c']}->{row['out_w']}x{row['out_h']}x{row['out_c']}",
                    "kernel": row["kernel"],
                    "stride": row["stride"],
                    "gmacs": row["estimated_gmacs"],
                    "priority": "gate" if rank <= 6 else "medium",
                    "rationale": "top Conv compute shape; must show low-level INT8 speed before mixed precision search.",
                }
            )
        for rank, row in enumerate(profile["structure_targets"], 1):
            targets.append(
                {
                    "profile": profile["name"],
                    "rank": rank,
                    "target_type": "structure_c2psa",
                    "layer": row["name"],
                    "paired_layer": "",
                    "shape": f"{row['out_w']}x{row['out_h']}x{row['out_c']}",
                    "kernel": "",
                    "stride": "",
                    "gmacs": row["estimated_gmacs"],
                    "priority": "exploratory",
                    "rationale": "attention-like MatMul/Softmax block; high novelty but requires speed lower-bound gate.",
                }
            )
    return targets


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "profile",
        "rank",
        "target_type",
        "layer",
        "paired_layer",
        "shape",
        "kernel",
        "stride",
        "gmacs",
        "priority",
        "rationale",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def table_top_layers(rows: Sequence[Dict[str, Any]], limit: int = 8) -> List[str]:
    lines = ["| Rank | Layer | Pair | Shape | Kernel | Stride | GMACs |", "|---:|---|---|---|---:|---:|---:|"]
    for rank, row in enumerate(rows[:limit], 1):
        pair = row.get("swish_name", "")
        lines.append(
            f"| {rank} | {row['name']} | {pair} | "
            f"{row['in_w']}x{row['in_h']}x{row['in_c']} -> {row['out_w']}x{row['out_h']}x{row['out_c']} | "
            f"{row['kernel']} | {row['stride']} | {float(row['estimated_gmacs']):.4f} |"
        )
    return lines


def write_md(path: Path, report: Dict[str, Any], targets_csv: str) -> None:
    lines = [
        "# P36 Bottleneck Map",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Purpose",
        "",
        "This report fixes the next optimization search space. A candidate must either improve the accepted 576 speed profile or preserve 640 accuracy while reducing native E2E latency.",
        "",
        "## Current Pareto Baseline",
        "",
        "| Profile | Input | Status | Total GMACs | Conv GMACs | Conv Layers | Swish Layers | Safe Conv->Swish | mAP50 | mAP50-95 | Native ms | FPS |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for profile in report["profiles"]:
        metrics = profile.get("metrics", {})
        lines.append(
            f"| {profile['name']} | {profile['input_size']} | {profile['status']} | "
            f"{float(profile.get('total_gmacs', 0.0)):.4f} | {float(profile.get('conv_gmacs', 0.0)):.4f} | "
            f"{profile.get('conv_layers', '-')} | {profile.get('swish_layers', '-')} | {profile.get('safe_conv_swish_pairs', '-')} | "
            f"{fmt_metric(metrics.get('map50'))} | {fmt_metric(metrics.get('map5095'))} | "
            f"{fmt_metric(metrics.get('native_total_ms'), 3)} | {fmt_metric(metrics.get('native_fps'), 2)} |"
        )

    lines.extend(["", "## FastSiLU Candidate Layers", ""])
    for profile in report["profiles"]:
        if profile.get("status") != "measured":
            continue
        lines.extend([f"### {profile['name']}", ""])
        lines.extend(table_top_layers(profile["fastsilu_targets"], 10))
        lines.append("")

    lines.extend(["## INT8 Viability Candidate Shapes", ""])
    for profile in report["profiles"]:
        if profile.get("status") != "measured":
            continue
        lines.extend([f"### {profile['name']}", ""])
        lines.extend(table_top_layers(profile["top_conv"], 8))
        lines.append("")

    lines.extend(
        [
            "## Structure-Level Candidates",
            "",
            "| Profile | Layer | Type | Shape | Priority | Reason |",
            "|---|---|---|---|---|---|",
        ]
    )
    for profile in report["profiles"]:
        if profile.get("status") != "measured":
            continue
        for row in profile["structure_targets"]:
            lines.append(
                f"| {profile['name']} | {row['name']} | {row['type']} | "
                f"{row['out_w']}x{row['out_h']}x{row['out_c']} | exploratory | "
                "Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |"
            )

    lines.extend(
        [
            "",
            "## Execution Decisions",
            "",
            "1. Run P37 INT8 viability before any mixed-precision COCO evaluation. If top Conv shapes do not pass the low-level gate, mixed precision stops as a negative result.",
            "2. Run P38/P39 FastSiLU next because 77 Swish layers and 71 safe Conv->Swish pairs make activation approximation the strongest bottom-operator innovation target.",
            "3. Keep C2PSA/attention replacement exploratory. Static GMAC contribution is not dominant, so it requires a measured speed lower bound before training or distillation.",
            "4. Any positive result must beat or extend the current 640/576 Pareto frontier, not only improve a local microbenchmark.",
            "",
            "## Evidence",
            "",
            f"- Raw JSON: `{report['json_path']}`",
            f"- Target CSV: `{targets_csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = [parse_profile(item) for item in args.profile]
    final_metrics = read_final_metrics(Path(args.final_json))
    profiles = [summarize_profile(spec, final_metrics, args.top_k) for spec in specs]
    targets = build_targets(profiles, args.top_k)
    report = {
        "timestamp": time.strftime("%F %T"),
        "final_json": args.final_json,
        "profiles": profiles,
        "targets": targets,
        "decision": {
            "next_first": "P37_INT8_viability_gate",
            "next_second": "P38_P39_distribution_aware_FastSiLU",
            "structure_track": "exploratory_only_until_speed_lower_bound",
        },
        "json_path": args.json,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), targets)
    write_md(Path(args.md), report, args.csv)
    print(f"bottleneck json: {args.json}")
    print(f"bottleneck csv: {args.csv}")
    print(f"bottleneck md: {args.md}")


if __name__ == "__main__":
    main()

