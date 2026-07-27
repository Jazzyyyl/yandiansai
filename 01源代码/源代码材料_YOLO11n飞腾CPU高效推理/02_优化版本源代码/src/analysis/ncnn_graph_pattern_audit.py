from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.analysis.ncnn_param_profile import estimate_layers, int_param, read_layers


Shape = Tuple[int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit YOLO NCNN graph patterns and align them with source-level timers")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--timer-csv", default="results/raw_csv/ncnn_source_timers_yolo11n_640.csv")
    parser.add_argument("--source-summary-json", default="results/json/ncnn_source_timers_yolo11n_640.json")
    parser.add_argument("--tail-window", type=int, default=60)
    parser.add_argument("--json", default="results/json/ncnn_graph_patterns_yolo11n_r3.json")
    parser.add_argument("--conv-swish-csv", default="results/raw_csv/ncnn_conv_swish_patterns_r3.csv")
    parser.add_argument("--layout-csv", default="results/raw_csv/ncnn_layout_tail_patterns_r3.csv")
    parser.add_argument("--md", default="docs/report/ncnn_graph_pattern_audit_r3.md")
    return parser.parse_args()


def to_int(value: Any, fallback: int = 0) -> int:
    try:
        if value == "":
            return fallback
        return int(float(value))
    except Exception:
        return fallback


def to_float(value: Any, fallback: float = 0.0) -> float:
    try:
        if value == "":
            return fallback
        return float(value)
    except Exception:
        return fallback


def row_shape(row: Dict[str, Any]) -> Optional[Shape]:
    w = to_int(row.get("out_w"))
    h = to_int(row.get("out_h"))
    c = to_int(row.get("out_c"))
    if w <= 0 or h <= 0 or c <= 0:
        return None
    return (w, h, c)


def shape_text(shape: Optional[Shape]) -> str:
    if not shape:
        return ""
    return f"{shape[0]}x{shape[1]}x{shape[2]}"


def build_maps(layers: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    producer: Dict[str, Dict[str, Any]] = {}
    consumers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for layer in layers:
        for top in layer["tops"]:
            producer[top] = layer
        for bottom in layer["bottoms"]:
            consumers[bottom].append(layer)
    return producer, consumers


def layer_indices(layers: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {str(layer["name"]): idx for idx, layer in enumerate(layers)}


def load_timer_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_summary(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def timer_logical_shape(row: Dict[str, Any]) -> Shape:
    w = to_int(row.get("w"))
    h = to_int(row.get("h"))
    c = to_int(row.get("c"))
    elempack = max(1, to_int(row.get("elempack"), 1))
    dims = to_int(row.get("dims"))
    if dims == 3:
        return (w, h, c * elempack)
    if dims == 2:
        return (w, h, elempack)
    return (w, h, c * elempack)


def shape_score(static_shape: Shape, timer_shape: Shape) -> int:
    score = 0
    if static_shape[0] == timer_shape[0]:
        score += 4
    if static_shape[1] == timer_shape[1]:
        score += 4
    if static_shape[2] == timer_shape[2]:
        score += 4
    if static_shape[0] == timer_shape[1] and static_shape[1] == timer_shape[0]:
        score += 2
    return score


def best_timer_match(timer_rows: Sequence[Dict[str, Any]], group: str, shape: Optional[Shape]) -> Dict[str, Any]:
    if not shape:
        return {}
    candidates = [row for row in timer_rows if row.get("group") == group]
    if not candidates:
        return {}
    ranked: List[Tuple[int, float, Dict[str, Any]]] = []
    for row in candidates:
        t_shape = timer_logical_shape(row)
        score = shape_score(shape, t_shape)
        # A channel-only match can assign small late-stage layers to large early
        # feature-map timers. Require spatial agreement before using a timer row.
        if score < 8:
            continue
        ranked.append((score, to_float(row.get("total_ms")), row))
    if not ranked:
        return {}
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    row = ranked[0][2]
    return {
        "timer_shape": row.get("shape", ""),
        "timer_logical_shape": shape_text(timer_logical_shape(row)),
        "timer_elempack": to_int(row.get("elempack")),
        "timer_calls": to_int(row.get("calls")),
        "timer_total_ms": to_float(row.get("total_ms")),
        "timer_mean_ms": to_float(row.get("mean_ms")),
        "timer_max_ms": to_float(row.get("max_ms")),
        "timer_tag": row.get("tag", ""),
    }


def output_blobs(layers: Sequence[Dict[str, Any]], consumers: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    outs: List[str] = []
    for layer in layers:
        for top in layer["tops"]:
            if not consumers.get(top):
                outs.append(top)
    return outs


def ancestor_layer_names(outputs: Sequence[str], producer: Dict[str, Dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    queue: deque[str] = deque(outputs)
    seen_blobs: set[str] = set(outputs)
    while queue:
        blob = queue.popleft()
        layer = producer.get(blob)
        if not layer:
            continue
        name = str(layer["name"])
        if name in names:
            continue
        names.add(name)
        for bottom in layer["bottoms"]:
            if bottom not in seen_blobs:
                seen_blobs.add(bottom)
                queue.append(bottom)
    return names


def direct_consumer_names(layer: Dict[str, Any], consumers: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    names: List[str] = []
    for top in layer["tops"]:
        names.extend(str(item["name"]) for item in consumers.get(top, []))
    return names


def is_safe_conv_swish(conv: Dict[str, Any], swish: Dict[str, Any], consumers: Dict[str, List[Dict[str, Any]]]) -> bool:
    if conv["type"] != "Convolution" or swish["type"] != "Swish":
        return False
    if len(conv["tops"]) != 1 or len(swish["bottoms"]) != 1 or len(swish["tops"]) != 1:
        return False
    top = conv["tops"][0]
    if swish["bottoms"][0] != top:
        return False
    if len(consumers.get(top, [])) != 1:
        return False
    if "9" in conv.get("params", {}):
        return False
    return True


def conv_swish_patterns(
    layers: Sequence[Dict[str, Any]],
    rows_by_name: Dict[str, Dict[str, Any]],
    consumers: Dict[str, List[Dict[str, Any]]],
    timer_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    idx_by_name = layer_indices(layers)
    for conv in layers:
        if conv["type"] not in {"Convolution", "ConvolutionDepthWise"} or len(conv["tops"]) != 1:
            continue
        next_layers = consumers.get(conv["tops"][0], [])
        if len(next_layers) != 1 or next_layers[0]["type"] != "Swish":
            continue
        swish = next_layers[0]
        conv_shape = row_shape(rows_by_name.get(str(conv["name"]), {}))
        swish_shape = row_shape(rows_by_name.get(str(swish["name"]), {})) or conv_shape
        conv_group = "depthwise_conv" if conv["type"] == "ConvolutionDepthWise" else "conv"
        conv_match = best_timer_match(timer_rows, conv_group, conv_shape)
        swish_match = best_timer_match(timer_rows, "swish", swish_shape)
        row = {
            "rank_key_ms": to_float(conv_match.get("timer_total_ms")) + to_float(swish_match.get("timer_total_ms")),
            "index": idx_by_name.get(str(conv["name"]), -1),
            "conv": conv["name"],
            "swish": swish["name"],
            "conv_type": conv["type"],
            "shape": shape_text(conv_shape),
            "out_w": conv_shape[0] if conv_shape else "",
            "out_h": conv_shape[1] if conv_shape else "",
            "out_c": conv_shape[2] if conv_shape else "",
            "kernel": f"{int_param(conv['params'], '1', 1)}x{int_param(conv['params'], '11', int_param(conv['params'], '1', 1))}",
            "stride": f"{int_param(conv['params'], '3', 1)}x{int_param(conv['params'], '13', int_param(conv['params'], '3', 1))}",
            "safe_fusable": is_safe_conv_swish(conv, swish, consumers),
            "conv_timer_ms": to_float(conv_match.get("timer_total_ms")),
            "swish_timer_ms": to_float(swish_match.get("timer_total_ms")),
            "combined_timer_ms": to_float(conv_match.get("timer_total_ms")) + to_float(swish_match.get("timer_total_ms")),
            "conv_timer_shape": conv_match.get("timer_shape", ""),
            "swish_timer_shape": swish_match.get("timer_shape", ""),
            "old_top": conv["tops"][0],
            "new_top": swish["tops"][0],
            "consumers": ",".join(direct_consumer_names(swish, consumers)),
            "decision_hint": "exact_fusion_already_negative_use_micro_epilogue_or_approx" if conv["type"] == "Convolution" else "low_priority_depthwise",
        }
        out.append(row)
    return sorted(out, key=lambda item: (float(item["combined_timer_ms"]), int(item["out_w"] or 0) * int(item["out_h"] or 0)), reverse=True)


def layout_patterns(
    layers: Sequence[Dict[str, Any]],
    rows_by_name: Dict[str, Dict[str, Any]],
    consumers: Dict[str, List[Dict[str, Any]]],
    output_ancestors: set[str],
    timer_rows: Sequence[Dict[str, Any]],
    tail_window: int,
) -> List[Dict[str, Any]]:
    idx_by_name = layer_indices(layers)
    tail_start = max(0, len(layers) - tail_window)
    groups = {
        "Concat": "concat",
        "Slice": "slice",
        "Split": "split",
    }
    out: List[Dict[str, Any]] = []
    for layer in layers:
        if layer["type"] not in groups:
            continue
        idx = idx_by_name.get(str(layer["name"]), -1)
        shape = row_shape(rows_by_name.get(str(layer["name"]), {}))
        match = best_timer_match(timer_rows, groups[str(layer["type"])], shape)
        is_tail = idx >= tail_start and str(layer["name"]) in output_ancestors
        row = {
            "rank_key_ms": to_float(match.get("timer_total_ms")),
            "index": idx,
            "layer": layer["name"],
            "type": layer["type"],
            "shape": shape_text(shape),
            "out_w": shape[0] if shape else "",
            "out_h": shape[1] if shape else "",
            "out_c": shape[2] if shape else "",
            "axis": int_param(layer.get("params", {}), "0" if layer["type"] == "Concat" else "1", 0),
            "bottoms": ",".join(layer["bottoms"]),
            "tops": ",".join(layer["tops"]),
            "input_count": len(layer["bottoms"]),
            "output_count": len(layer["tops"]),
            "consumers": ",".join(direct_consumer_names(layer, consumers)),
            "is_output_ancestor": str(layer["name"]) in output_ancestors,
            "is_tail_window": idx >= tail_start,
            "is_tail_decode_candidate": is_tail,
            "timer_ms": to_float(match.get("timer_total_ms")),
            "timer_shape": match.get("timer_shape", ""),
            "timer_tag": match.get("timer_tag", ""),
            "decision_hint": "tail_decode_fusion_candidate" if is_tail else "layout_repacking_candidate",
        }
        out.append(row)
    return sorted(out, key=lambda item: (bool(item["is_tail_decode_candidate"]), float(item["timer_ms"])), reverse=True)


def group_totals(summary: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    groups = summary.get("groups", [])
    totals: Dict[str, Dict[str, float]] = {}
    for group in groups:
        name = str(group.get("group", ""))
        if not name:
            continue
        totals[name] = {
            "total_ms": to_float(group.get("total_ms")),
            "share": to_float(group.get("share")),
            "calls": to_float(group.get("calls")),
        }
    return totals


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def write_md(
    path: Path,
    report: Dict[str, Any],
    conv_rows: Sequence[Dict[str, Any]],
    layout_rows: Sequence[Dict[str, Any]],
) -> None:
    group = report["timer_group_totals"]
    layout_share = report["layout_share"]
    swish_share = report["swish_share"]
    conv_share = report["conv_share"]
    lines = [
        "# R3 NCNN Graph Pattern Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Param: `{report['param']}`",
        f"- Input size: `{report['input_size']}`",
        f"- Timer CSV: `{report['timer_csv']}`",
        f"- Output blobs: `{', '.join(report['output_blobs'])}`",
        "",
        "## Timer Summary",
        "",
        "| Group | Total ms | Share |",
        "|---|---:|---:|",
    ]
    for name in ["conv", "depthwise_conv", "swish", "concat", "slice", "convert_packing", "split"]:
        item = group.get(name, {})
        lines.append(f"| {name} | {float(item.get('total_ms', 0.0)):.4f} | {pct(float(item.get('share', 0.0)))} |")
    lines.extend(
        [
            "",
            f"- Conv/DW share: `{pct(conv_share)}`",
            f"- Swish share: `{pct(swish_share)}`",
            f"- Layout share: `{pct(layout_share)}`",
            "",
            "## Top Conv+Swish Candidates",
            "",
            "| Rank | Conv | Swish | Shape | Conv ms | Swish ms | Combined ms | Safe | Hint |",
            "|---:|---|---|---|---:|---:|---:|---|---|",
        ]
    )
    for rank, row in enumerate(conv_rows[:15], 1):
        lines.append(
            f"| {rank} | `{row['conv']}` | `{row['swish']}` | {row['shape']} | "
            f"{float(row['conv_timer_ms']):.4f} | {float(row['swish_timer_ms']):.4f} | "
            f"{float(row['combined_timer_ms']):.4f} | {row['safe_fusable']} | `{row['decision_hint']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Layout/Tail Candidates",
            "",
            "| Rank | Layer | Type | Shape | Timer ms | Tail Decode | Consumers | Hint |",
            "|---:|---|---|---|---:|---|---|---|",
        ]
    )
    for rank, row in enumerate(layout_rows[:20], 1):
        lines.append(
            f"| {rank} | `{row['layer']}` | {row['type']} | {row['shape']} | "
            f"{float(row['timer_ms']):.4f} | {row['is_tail_decode_candidate']} | "
            f"`{row['consumers']}` | `{row['decision_hint']}` |"
        )
    lines.extend(
        [
            "",
            "## R3 Decision",
            "",
            "- `Tail Decode/Layout` remains the first R3 branch because layout operations hold a stable double-digit share and include a concrete tail subgraph near `out0`.",
            "- `Conv+Swish` remains a second branch only if it moves beyond the previous exact `activation_type=7` rewrite, which was correct but speed-negative. The next valid attempt is a true epilogue/micro-kernel or gated approximation.",
            "- `DepthWise` is not a main branch because its source-timer share is below 1%.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- Conv+Swish CSV: `{report['conv_swish_csv']}`",
            f"- Layout CSV: `{report['layout_csv']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    param = Path(args.param)
    layers = read_layers(param)
    rows = estimate_layers(layers, args.input_size)
    rows_by_name = {str(row["name"]): row for row in rows}
    producer, consumers = build_maps(layers)
    outs = output_blobs(layers, consumers)
    ancestors = ancestor_layer_names(outs, producer)
    timer_rows = load_timer_rows(Path(args.timer_csv))
    summary = load_summary(Path(args.source_summary_json))
    totals = group_totals(summary)
    conv_rows = conv_swish_patterns(layers, rows_by_name, consumers, timer_rows)
    layout_rows = layout_patterns(layers, rows_by_name, consumers, ancestors, timer_rows, args.tail_window)
    op_counts = Counter(str(layer["type"]) for layer in layers)
    layout_share = sum(float(totals.get(name, {}).get("share", 0.0)) for name in ["concat", "slice", "convert_packing", "split"])
    swish_share = float(totals.get("swish", {}).get("share", 0.0))
    conv_share = sum(float(totals.get(name, {}).get("share", 0.0)) for name in ["conv", "depthwise_conv"])
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": str(param),
        "input_size": args.input_size,
        "timer_csv": args.timer_csv,
        "source_summary_json": args.source_summary_json,
        "output_blobs": outs,
        "op_counts": dict(op_counts),
        "timer_group_totals": totals,
        "layout_share": layout_share,
        "swish_share": swish_share,
        "conv_share": conv_share,
        "conv_swish_count": len(conv_rows),
        "safe_conv_swish_count": sum(1 for row in conv_rows if row["safe_fusable"]),
        "layout_candidate_count": len(layout_rows),
        "tail_decode_candidate_count": sum(1 for row in layout_rows if row["is_tail_decode_candidate"]),
        "conv_swish_patterns": conv_rows,
        "layout_patterns": layout_rows,
        "decision": {
            "primary_branch": "tail_decode_layout_fusion" if layout_share >= 0.10 else "conv_swish_micro_epilogue",
            "secondary_branch": "conv_swish_micro_epilogue_or_approx" if swish_share >= 0.05 else "shape_specific_conv",
            "reject_depthwise_as_primary": float(totals.get("depthwise_conv", {}).get("share", 0.0)) < 0.02,
        },
        "json_path": args.json,
        "conv_swish_csv": args.conv_swish_csv,
        "layout_csv": args.layout_csv,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        Path(args.conv_swish_csv),
        conv_rows,
        [
            "index",
            "conv",
            "swish",
            "conv_type",
            "shape",
            "out_w",
            "out_h",
            "out_c",
            "kernel",
            "stride",
            "safe_fusable",
            "conv_timer_ms",
            "swish_timer_ms",
            "combined_timer_ms",
            "conv_timer_shape",
            "swish_timer_shape",
            "old_top",
            "new_top",
            "consumers",
            "decision_hint",
        ],
    )
    write_csv(
        Path(args.layout_csv),
        layout_rows,
        [
            "index",
            "layer",
            "type",
            "shape",
            "out_w",
            "out_h",
            "out_c",
            "axis",
            "bottoms",
            "tops",
            "input_count",
            "output_count",
            "consumers",
            "is_output_ancestor",
            "is_tail_window",
            "is_tail_decode_candidate",
            "timer_ms",
            "timer_shape",
            "timer_tag",
            "decision_hint",
        ],
    )
    write_md(Path(args.md), report, conv_rows, layout_rows)
    print(f"graph audit json: {args.json}")
    print(f"conv+swish csv: {args.conv_swish_csv}")
    print(f"layout csv: {args.layout_csv}")
    print(f"graph audit md: {args.md}")
    print(f"primary branch: {report['decision']['primary_branch']}")
    print(f"secondary branch: {report['decision']['secondary_branch']}")


if __name__ == "__main__":
    main()

