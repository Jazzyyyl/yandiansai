from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.analysis.ncnn_param_profile import estimate_layers, read_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explore graph-level innovation targets in a YOLO NCNN param file")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--sizes", default="640,576,512")
    parser.add_argument("--json", default="results/json/graph_innovation_yolo11n.json")
    parser.add_argument("--csv", default="results/raw_csv/graph_innovation_yolo11n.csv")
    parser.add_argument("--md", default="docs/report/graph_innovation_exploration.md")
    return parser.parse_args()


def parse_size_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def blob_maps(layers: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    producer: Dict[str, Dict[str, Any]] = {}
    consumers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for layer in layers:
        for top in layer["tops"]:
            producer[top] = layer
        for bottom in layer["bottoms"]:
            consumers[bottom].append(layer)
    return producer, consumers


def row_by_name(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row["name"]): row for row in rows}


def layer_index(layers: List[Dict[str, Any]]) -> Dict[str, int]:
    return {str(layer["name"]): idx for idx, layer in enumerate(layers)}


def explore_conv_swish(layers: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    _, consumers = blob_maps(layers)
    rows_by_name = row_by_name(rows)
    pairs: List[Dict[str, Any]] = []
    for layer in layers:
        if layer["type"] not in {"Convolution", "ConvolutionDepthWise"} or len(layer["tops"]) != 1:
            continue
        top = layer["tops"][0]
        next_layers = consumers.get(top, [])
        if len(next_layers) != 1 or next_layers[0]["type"] != "Swish":
            continue
        conv_row = rows_by_name.get(layer["name"], {})
        out_w = int(conv_row.get("out_w") or 0)
        out_h = int(conv_row.get("out_h") or 0)
        out_c = int(conv_row.get("out_c") or 0)
        elems = out_w * out_h * out_c
        pairs.append(
            {
                "innovation": "B_conv_swish_operator",
                "conv": layer["name"],
                "swish": next_layers[0]["name"],
                "conv_type": layer["type"],
                "shape": f"{out_w}x{out_h}x{out_c}",
                "elements": elems,
                "estimated_gmacs": float(conv_row.get("estimated_gmacs") or 0.0),
                "weight_mb": float(conv_row.get("weight_mb") or 0.0),
                "risk": "medium",
                "experiment": "test Conv+Swish fusion or approximate Swish only if NCNN supports equivalent activation semantics",
            }
        )
    return sorted(pairs, key=lambda row: (float(row["estimated_gmacs"]), int(row["elements"])), reverse=True)


def explore_attention(layers: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    idx_by_name = layer_index(layers)
    rows_by_name = row_by_name(rows)
    targets: List[Dict[str, Any]] = []
    for layer in layers:
        if layer["type"] != "Softmax":
            continue
        idx = idx_by_name[layer["name"]]
        window = layers[max(0, idx - 6) : min(len(layers), idx + 8)]
        types = Counter(str(item["type"]) for item in window)
        if types.get("MatMul", 0) == 0:
            continue
        related = [item["name"] for item in window if item["type"] in {"MatMul", "Softmax", "Convolution", "ConvolutionDepthWise", "Reshape", "Permute"}]
        gmacs = sum(float(rows_by_name.get(name, {}).get("estimated_gmacs") or 0.0) for name in related)
        weight_mb = sum(float(rows_by_name.get(name, {}).get("weight_mb") or 0.0) for name in related)
        targets.append(
            {
                "innovation": "C_attention_structure",
                "anchor": layer["name"],
                "layers": ",".join(related),
                "matmul_count": int(types.get("MatMul", 0)),
                "softmax_count": int(types.get("Softmax", 0)),
                "estimated_gmacs_local": gmacs,
                "weight_mb_local": weight_mb,
                "risk": "high",
                "experiment": "bypass or lightweight-replace attention block, then run subset-500 accuracy gate before any full benchmark",
            }
        )
    return targets


def input_size_ladder(param: Path, sizes: List[int]) -> List[Dict[str, Any]]:
    layers = read_layers(param)
    rows: List[Dict[str, Any]] = []
    base_gmacs = 0.0
    for size in sizes:
        est = estimate_layers(layers, size)
        total_gmacs = sum(float(row.get("estimated_gmacs") or 0.0) for row in est)
        if size == max(sizes):
            base_gmacs = total_gmacs
        rows.append(
            {
                "innovation": "E_input_size_strategy",
                "input_size": size,
                "estimated_gmacs": total_gmacs,
                "relative_compute": total_gmacs / base_gmacs if base_gmacs else 0.0,
                "risk": "medium" if size >= 576 else "high",
                "experiment": "validate mAP on COCO subset before using as final route",
            }
        )
    if base_gmacs:
        for row in rows:
            row["relative_compute"] = float(row["estimated_gmacs"]) / base_gmacs
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "innovation",
        "conv",
        "swish",
        "anchor",
        "layers",
        "conv_type",
        "shape",
        "elements",
        "input_size",
        "estimated_gmacs",
        "estimated_gmacs_local",
        "relative_compute",
        "weight_mb",
        "weight_mb_local",
        "matmul_count",
        "softmax_count",
        "risk",
        "experiment",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    conv_swish = report["conv_swish_pairs"]
    attention = report["attention_targets"]
    ladder = report["input_size_ladder"]
    op_counts = report["op_counts"]
    lines = [
        "# Graph Innovation Exploration",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Scope",
        "",
        f"- Param: `{report['param']}`",
        f"- Input size: `{report['input_size']}`",
        f"- Operator mix: Conv={op_counts.get('Convolution', 0)}, Swish={op_counts.get('Swish', 0)}, "
        f"DepthWise={op_counts.get('ConvolutionDepthWise', 0)}, MatMul={op_counts.get('MatMul', 0)}, Softmax={op_counts.get('Softmax', 0)}.",
        "",
        "## B. Conv + Swish Operator Target",
        "",
        f"- Direct Conv->Swish pairs: `{len(conv_swish)}`.",
        "- Interpretation: this is the strongest operator-level direction because it hits the dominant repeated pattern.",
        "- Gate: only claim success after a runnable fused/approximate path improves model latency by at least 5% and passes COCO subset accuracy.",
        "",
        "| Rank | Conv | Swish | Shape | GMACs | Elements | Risk |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for rank, row in enumerate(conv_swish[:12], 1):
        lines.append(
            f"| {rank} | {row['conv']} | {row['swish']} | {row['shape']} | "
            f"{float(row['estimated_gmacs']):.3f} | {int(row['elements'])} | {row['risk']} |"
        )
    lines.extend(
        [
            "",
            "## C. Attention/C2PSA Structure Target",
            "",
            f"- Attention-like MatMul/Softmax targets: `{len(attention)}`.",
            "- Interpretation: this is a high-risk structure innovation. It has more novelty than backend tuning, but can easily damage accuracy.",
            "- Gate: bypass/lightweight replacement must first pass COCO subset-500 before any full benchmark.",
            "",
            "| Anchor | MatMul | Softmax | Local GMACs | Risk | Layers |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for row in attention:
        lines.append(
            f"| {row['anchor']} | {row['matmul_count']} | {row['softmax_count']} | "
            f"{float(row['estimated_gmacs_local']):.3f} | {row['risk']} | `{row['layers']}` |"
        )
    lines.extend(
        [
            "",
            "## E. Input Size Strategy",
            "",
            "| Size | Estimated GMACs | Relative Compute | Risk |",
            "|---:|---:|---:|---|",
        ]
    )
    for row in ladder:
        lines.append(
            f"| {row['input_size']} | {float(row['estimated_gmacs']):.3f} | "
            f"{float(row['relative_compute']):.3f} | {row['risk']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Keep A (`NCNN packing/layout`) as the validated core innovation.",
            "- Promote B to the first new experiment because Conv+Swish dominates the graph and is repeated enough to justify engineering effort.",
            "- Treat C as a second high-novelty experiment, but require strict accuracy gates because attention bypass changes model semantics.",
            "- Treat E as a system strategy rather than a model innovation; it should be compared only after mAP is measured.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    param = Path(args.param)
    layers = read_layers(param)
    rows = estimate_layers(layers, args.input_size)
    op_counts = Counter(layer["type"] for layer in layers)
    conv_swish = explore_conv_swish(layers, rows)
    attention = explore_attention(layers, rows)
    ladder = input_size_ladder(param, parse_size_list(args.sizes))
    all_rows: List[Dict[str, Any]] = []
    all_rows.extend(conv_swish)
    all_rows.extend(attention)
    all_rows.extend(ladder)
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": str(param),
        "input_size": args.input_size,
        "op_counts": dict(op_counts),
        "conv_swish_pairs": conv_swish,
        "attention_targets": attention,
        "input_size_ladder": ladder,
        "next_experiments": [
            "B: benchmark Conv+Swish fusion or approximation if NCNN param/runtime supports it",
            "C: attempt attention/C2PSA bypass only on subset-500 gate",
            "D: candidate pruning benchmark from real NMS candidates",
            "E: input size ladder on COCO subset-500",
        ],
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), all_rows)
    write_md(Path(args.md), report)
    print(f"graph innovation json: {args.json}")
    print(f"graph innovation csv: {args.csv}")
    print(f"graph innovation md: {args.md}")
    print(f"conv_swish_pairs: {len(conv_swish)}")
    print(f"attention_targets: {len(attention)}")


if __name__ == "__main__":
    main()

