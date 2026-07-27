from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.analysis.ncnn_param_profile import estimate_layers, read_layers


TAIL_BLOBS = {"267", "282", "297", "301", "302", "303", "out0"}
TAIL_TYPES = {"Reshape", "Concat", "Slice", "Permute", "Softmax", "Convolution", "MemoryData", "Split", "BinaryOp", "Sigmoid"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze YOLO11n NCNN tail subgraph for fast tail decode fusion")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--seed-blobs", default="267,282,297,301,302,303,out0")
    parser.add_argument("--json", default="results/json/r3_tail_subgraph_yolo11n_640.json")
    parser.add_argument("--csv", default="results/raw_csv/r3_tail_subgraph_yolo11n_640.csv")
    parser.add_argument("--md", default="docs/report/r3_tail_subgraph_analysis_640.md")
    return parser.parse_args()


def build_maps(layers: Sequence[Dict[str, Any]]) -> tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    producer: Dict[str, Dict[str, Any]] = {}
    consumers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for layer in layers:
        for top in layer["tops"]:
            producer[top] = layer
        for bottom in layer["bottoms"]:
            consumers[bottom].append(layer)
    return producer, consumers


def collect_tail_layers(
    seed_blobs: Sequence[str],
    producer: Dict[str, Dict[str, Any]],
    consumers: Dict[str, List[Dict[str, Any]]],
) -> set[str]:
    selected: set[str] = set()
    seen_blobs: set[str] = set(seed_blobs)
    q: deque[str] = deque(seed_blobs)
    while q:
        blob = q.popleft()
        prod = producer.get(blob)
        if prod and prod["type"] in TAIL_TYPES:
            selected.add(str(prod["name"]))
            for bottom in prod["bottoms"]:
                if bottom not in seen_blobs:
                    seen_blobs.add(bottom)
                    q.append(bottom)
        for cons in consumers.get(blob, []):
            if cons["type"] in TAIL_TYPES:
                selected.add(str(cons["name"]))
                for top in cons["tops"]:
                    if top not in seen_blobs:
                        seen_blobs.add(top)
                        q.append(top)
    return selected


def shape_text(row: Dict[str, Any]) -> str:
    w, h, c = row.get("out_w", ""), row.get("out_h", ""), row.get("out_c", "")
    if w == "" or h == "" or c == "":
        return ""
    return f"{w}x{h}x{c}"


def classify(layer: Dict[str, Any]) -> str:
    name = str(layer["name"])
    typ = str(layer["type"])
    if name in {"reshape_169", "reshape_170", "reshape_171", "cat_20", "split_10"}:
        return "layout_fusion_candidate"
    if name in {"reshape_172", "transpose_179", "softmax_2", "conv_83", "reshape_173", "sub_15", "add_16", "add_17", "div_18", "sub_19", "mul_20"}:
        return "math_decode_keep_or_reimplement"
    if typ == "Sigmoid":
        return "score_sigmoid_reimplement"
    if name == "cat_22":
        return "final_concat_avoid"
    if typ in {"Reshape", "Concat", "Slice", "Split"}:
        return "layout_or_copy"
    return "support"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = ["index", "type", "name", "bottoms", "tops", "shape", "role", "consumers", "params"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    rows = report["rows"]
    lines = [
        "# R3 Tail Subgraph Analysis",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Param: `{report['param']}`",
        f"- Input size: `{report['input_size']}`",
        f"- Seed blobs: `{', '.join(report['seed_blobs'])}`",
        "",
        "## Tail Path",
        "",
        "| Index | Layer | Type | Top Shape | Role | Consumers |",
        "|---:|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['index']} | `{row['name']}` | {row['type']} | {row['shape']} | "
            f"`{row['role']}` | `{row['consumers']}` |"
        )
    lines.extend(
        [
            "",
            "## Optimization Interpretation",
            "",
            "- First prototype should start from blob `301`: it has already merged the three detection scales and lets us replace `split_10 -> DFL decode -> sigmoid -> cat_22` in C++.",
            "- Higher-upside prototype should start from blobs `267/282/297`: it can avoid `reshape_169/170/171` and `cat_20`, but requires reconstructing the three-scale flatten order exactly.",
            "- The math path `DFL softmax + integral + anchor/stride decode + sigmoid` must be preserved or reimplemented with verified numerical consistency.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{report['json_path']}`",
            f"- CSV: `{report['csv_path']}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    param = Path(args.param)
    layers = read_layers(param)
    estimated = {str(row["name"]): row for row in estimate_layers(layers, args.input_size)}
    producer, consumers = build_maps(layers)
    seed_blobs = [item.strip() for item in args.seed_blobs.split(",") if item.strip()]
    selected = collect_tail_layers(seed_blobs, producer, consumers)
    index_by_name = {str(layer["name"]): idx for idx, layer in enumerate(layers)}
    rows: List[Dict[str, Any]] = []
    for layer in layers:
        name = str(layer["name"])
        if name not in selected:
            continue
        est = estimated.get(name, {})
        rows.append(
            {
                "index": index_by_name[name],
                "type": layer["type"],
                "name": name,
                "bottoms": ",".join(layer["bottoms"]),
                "tops": ",".join(layer["tops"]),
                "shape": shape_text(est),
                "role": classify(layer),
                "consumers": ",".join(str(c["name"]) for top in layer["tops"] for c in consumers.get(top, [])),
                "params": " ".join(f"{k}={v}" for k, v in layer.get("params", {}).items()),
            }
        )
    rows.sort(key=lambda row: int(row["index"]))
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": str(param),
        "input_size": args.input_size,
        "seed_blobs": seed_blobs,
        "rows": rows,
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report)
    print(f"tail subgraph json: {args.json}")
    print(f"tail subgraph csv: {args.csv}")
    print(f"tail subgraph md: {args.md}")
    print(f"layers: {len(rows)}")


if __name__ == "__main__":
    main()

