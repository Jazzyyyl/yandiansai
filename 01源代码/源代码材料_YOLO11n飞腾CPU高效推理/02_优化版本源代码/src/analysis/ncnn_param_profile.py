from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static NCNN param/operator profile for YOLO models")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--json", default="results/json/ncnn_param_profile_yolo11n.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_param_profile_yolo11n.csv")
    parser.add_argument("--md", default="docs/report/ncnn_layer_profile.md")
    return parser.parse_args()


def parse_param_token(token: str) -> Tuple[str, str]:
    key, value = token.split("=", 1)
    return key, value


def parse_line(line: str) -> Dict[str, Any]:
    parts = line.split()
    layer_type = parts[0]
    name = parts[1]
    bottom_count = int(parts[2])
    top_count = int(parts[3])
    bottoms = parts[4 : 4 + bottom_count]
    tops = parts[4 + bottom_count : 4 + bottom_count + top_count]
    raw_params = parts[4 + bottom_count + top_count :]
    params: Dict[str, str] = {}
    for token in raw_params:
        if "=" in token:
            key, value = parse_param_token(token)
            params[key] = value
    return {
        "type": layer_type,
        "name": name,
        "bottoms": bottoms,
        "tops": tops,
        "params": params,
        "raw": line,
    }


def read_layers(path: Path) -> List[Dict[str, Any]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    return [parse_line(line) for line in lines[2:]]


def int_param(params: Dict[str, str], key: str, fallback: int = 0) -> int:
    try:
        return int(float(params.get(key, fallback)))
    except Exception:
        return fallback


def parse_slice_sizes(params: Dict[str, str]) -> List[int]:
    raw = params.get("-23300", "")
    if "," not in raw:
        return []
    parts = raw.split(",")
    try:
        count = int(parts[0])
        return [int(float(v)) for v in parts[1 : 1 + count]]
    except Exception:
        return []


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


def estimate_layers(layers: List[Dict[str, Any]], input_size: int) -> List[Dict[str, Any]]:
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
        weight_count = int_param(params, "6")
        note = ""

        if layer_type == "Input":
            out_shapes = [(input_size, input_size, 3)]
        elif layer_type in {"Convolution", "ConvolutionDepthWise"} and in_shape:
            out_shape = conv_output_shape(in_shape, params)
            out_shapes = [out_shape]
            k_w = int_param(params, "1", 1)
            k_h = int_param(params, "11", k_w)
            groups = int_param(params, "7", 1) if layer_type == "ConvolutionDepthWise" else 1
            in_c = in_shape[2]
            out_c = out_shape[2]
            macs = out_shape[0] * out_shape[1] * out_c * k_w * k_h * max(1, in_c // groups)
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
        elif layer_type in {"Swish", "Sigmoid", "Split", "BinaryOp"} and in_shape:
            out_shapes = [in_shape for _ in tops]
        else:
            if in_shape:
                out_shapes = [in_shape for _ in tops]
                note = "shape propagated approximately"

        for top, shape in zip(tops, out_shapes):
            shapes[top] = shape

        out_shape = out_shapes[0] if out_shapes else ("", "", "")
        rows.append(
            {
                "index": idx,
                "type": layer_type,
                "name": layer["name"],
                "bottoms": ",".join(bottoms),
                "tops": ",".join(tops),
                "out_w": out_shape[0],
                "out_h": out_shape[1],
                "out_c": out_shape[2],
                "weight_count": weight_count,
                "weight_mb": weight_count * 4 / (1024 * 1024),
                "estimated_macs": macs,
                "estimated_gmacs": macs / 1e9,
                "note": note,
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "index",
        "type",
        "name",
        "bottoms",
        "tops",
        "out_w",
        "out_h",
        "out_c",
        "weight_count",
        "weight_mb",
        "estimated_macs",
        "estimated_gmacs",
        "note",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, param_path: Path, rows: List[Dict[str, Any]], op_counts: Counter[str]) -> None:
    by_type: Dict[str, Dict[str, float]] = defaultdict(lambda: {"layers": 0, "weight_mb": 0.0, "gmacs": 0.0})
    for row in rows:
        item = by_type[str(row["type"])]
        item["layers"] += 1
        item["weight_mb"] += float(row["weight_mb"] or 0.0)
        item["gmacs"] += float(row["estimated_gmacs"] or 0.0)
    top_weight = sorted(rows, key=lambda r: float(r["weight_mb"] or 0.0), reverse=True)[:15]
    top_macs = sorted(rows, key=lambda r: float(r["estimated_gmacs"] or 0.0), reverse=True)[:15]
    lines = [
        "# NCNN Layer and Operator Profile",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Param: `{param_path}`",
        "- This is a static graph profile. MAC estimates are approximate and intended to choose optimization targets.",
        "",
        "## Operator Mix",
        "",
        "| Operator | Layers | Weight MB | Estimated GMACs |",
        "|---|---:|---:|---:|",
    ]
    for op, stats in sorted(by_type.items(), key=lambda kv: (-kv[1]["gmacs"], kv[0])):
        lines.append(f"| {op} | {int(stats['layers'])} | {stats['weight_mb']:.3f} | {stats['gmacs']:.3f} |")
    lines.extend(["", "## Top Layers by Estimated MACs", "", "| Layer | Type | Shape | Weight MB | GMACs |", "|---|---|---|---:|---:|"])
    for row in top_macs:
        lines.append(
            f"| {row['name']} | {row['type']} | {row['out_w']}x{row['out_h']}x{row['out_c']} | "
            f"{float(row['weight_mb']):.3f} | {float(row['estimated_gmacs']):.3f} |"
        )
    lines.extend(["", "## Top Layers by Weight", "", "| Layer | Type | Shape | Weight MB | GMACs |", "|---|---|---|---:|---:|"])
    for row in top_weight:
        lines.append(
            f"| {row['name']} | {row['type']} | {row['out_w']}x{row['out_h']}x{row['out_c']} | "
            f"{float(row['weight_mb']):.3f} | {float(row['estimated_gmacs']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Innovation Targets",
            "",
            "- Dense `Convolution + Swish` chains dominate the graph and are the primary operator-level target.",
            "- The attention block contains `MatMul` and `Softmax`, making it the first structure-ablation target.",
            "- Current NCNN E2E timing is flat across thread counts, so operator packing/layout and cache behavior should be profiled before adding more threads.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    param_path = Path(args.param)
    layers = read_layers(param_path)
    rows = estimate_layers(layers, args.input_size)
    op_counts = Counter(row["type"] for row in rows)
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": str(param_path),
        "input_size": args.input_size,
        "op_counts": dict(op_counts),
        "total_weight_mb": sum(float(r["weight_mb"] or 0.0) for r in rows),
        "total_estimated_gmacs": sum(float(r["estimated_gmacs"] or 0.0) for r in rows),
        "rows": rows,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), param_path, rows, op_counts)
    print(f"profile json: {args.json}")
    print(f"profile csv: {args.csv}")
    print(f"profile md: {args.md}")
    print(f"estimated GMACs: {report['total_estimated_gmacs']:.3f}")


if __name__ == "__main__":
    main()

