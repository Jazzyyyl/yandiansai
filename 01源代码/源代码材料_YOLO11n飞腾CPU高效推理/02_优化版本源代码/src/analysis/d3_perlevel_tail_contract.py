from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.ncnn_param_profile import parse_slice_sizes, read_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the NCNN output contract for D3 per-level RegMax tail decode")
    parser.add_argument("--param", default="models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param")
    parser.add_argument("--input-size", type=int, default=576)
    parser.add_argument("--regmaxes", default="12,12,12")
    parser.add_argument("--rp-ranges", default="")
    parser.add_argument("--centers", default="")
    parser.add_argument("--classes", type=int, default=80)
    parser.add_argument("--json", default="results/json/d3_perlevel_all12_detectcal_tail_contract.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_perlevel_all12_detectcal_tail_contract.csv")
    parser.add_argument("--md", default="docs/report/d3_perlevel_all12_detectcal_tail_contract.md")
    return parser.parse_args()


def int_param(params: Dict[str, str], key: str, fallback: int = 0) -> int:
    try:
        return int(float(params.get(key, fallback)))
    except Exception:
        return fallback


def parse_ints(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.replace(";", ",").split(",") if item.strip()]


def parse_floats(raw: str) -> List[float]:
    return [float(item.strip()) for item in raw.replace(";", ",").split(",") if item.strip()]


def parse_centers(raw: str, regmaxes: Sequence[int], rp_ranges: Sequence[float]) -> List[List[float]]:
    if not raw.strip():
        centers: List[List[float]] = []
        for idx, regmax in enumerate(regmaxes):
            rp_range = rp_ranges[idx] if idx < len(rp_ranges) else 0.0
            if rp_range > 0 and regmax > 1:
                centers.append([float(rp_range) * i / float(regmax - 1) for i in range(regmax)])
            else:
                centers.append([float(i) for i in range(regmax)])
        return centers
    groups = [group.strip() for group in raw.split(";") if group.strip()]
    if len(groups) == 1 and len(regmaxes) == 3:
        values = [float(item.strip()) for item in groups[0].replace(",", " ").split() if item.strip()]
        if len(values) != regmaxes[0]:
            raise ValueError("--centers length must match regmax when one shared group is supplied")
        return [values[:] for _ in regmaxes]
    if len(groups) != len(regmaxes):
        raise ValueError("--centers must be either one group or one semicolon-separated group per level")
    centers: List[List[float]] = []
    for group, regmax in zip(groups, regmaxes):
        values = [float(item.strip()) for item in group.replace(",", " ").split() if item.strip()]
        if len(values) != regmax:
            raise ValueError("center count must match level regmax")
        centers.append(values)
    return centers


def producer_maps(layers: Sequence[Dict[str, Any]]) -> tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    producers: Dict[str, Dict[str, Any]] = {}
    consumers: Dict[str, List[Dict[str, Any]]] = {}
    for layer in layers:
        for top in layer["tops"]:
            producers[top] = layer
        for bottom in layer["bottoms"]:
            consumers.setdefault(bottom, []).append(layer)
    return producers, consumers


def layer_index(layers: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {str(layer["name"]): idx for idx, layer in enumerate(layers)}


def output_blobs(layers: Sequence[Dict[str, Any]], consumers: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    tops = [top for layer in layers for top in layer["tops"]]
    return [blob for blob in tops if not consumers.get(blob)]


def find_perlevel_slices(layers: Sequence[Dict[str, Any]], classes: int) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for layer in layers:
        if layer["type"] != "Slice" or len(layer["bottoms"]) != 1 or len(layer["tops"]) != 2:
            continue
        sizes = parse_slice_sizes(layer.get("params", {}))
        axis = int_param(layer.get("params", {}), "1", -1)
        if axis != 0 or len(sizes) != 2 or sizes[1] != classes or sizes[0] % 4 != 0:
            continue
        candidates.append(
            {
                "slice_layer": layer["name"],
                "raw_blob": layer["bottoms"][0],
                "box_blob": layer["tops"][0],
                "cls_blob": layer["tops"][1],
                "box_features": sizes[0],
                "classes": sizes[1],
            }
        )
    return candidates


def find_first_consumer(consumers: Dict[str, List[Dict[str, Any]]], blob: str, layer_type: str) -> Dict[str, Any] | None:
    for layer in consumers.get(blob, []):
        if layer["type"] == layer_type:
            return layer
    return None


def build_levels(args: argparse.Namespace, layers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    producers, consumers = producer_maps(layers)
    indexes = layer_index(layers)
    regmaxes = parse_ints(args.regmaxes)
    rp_ranges = parse_floats(args.rp_ranges)
    centers = parse_centers(args.centers, regmaxes, rp_ranges)
    candidates = find_perlevel_slices(layers, args.classes)

    levels: List[Dict[str, Any]] = []
    for item in candidates:
        raw_producer = producers.get(item["raw_blob"], {})
        raw_params = raw_producer.get("params", {})
        anchors = int_param(raw_params, "0", 0) if raw_producer.get("type") == "Reshape" else 0
        features = int_param(raw_params, "1", item["box_features"] + item["classes"])
        if anchors <= 0:
            continue
        side = int(round(math.sqrt(anchors)))
        if side * side != anchors:
            continue
        stride = args.input_size // side if side > 0 else 0
        if stride not in {8, 16, 32}:
            continue
        regmax = item["box_features"] // 4
        cls_sigmoid = find_first_consumer(consumers, item["cls_blob"], "Sigmoid")
        decoded_box = None
        for consumer in consumers.get(item["box_blob"], []):
            if consumer["type"] == "Reshape":
                # Follow this DFL path to the first BinaryOp mul with the stride MemoryData.
                pass
        levels.append(
            {
                "level": f"P{int(math.log2(stride))}" if stride > 0 else f"S{stride}",
                "stride": stride,
                "grid": [side, side],
                "anchors": anchors,
                "raw_blob": item["raw_blob"],
                "box_blob": item["box_blob"],
                "cls_blob": item["cls_blob"],
                "cls_sigmoid_blob": cls_sigmoid["tops"][0] if cls_sigmoid else "",
                "decoded_box_blob": decoded_box or "",
                "raw_layer": raw_producer.get("name", ""),
                "slice_layer": item["slice_layer"],
                "layer_index": indexes.get(str(item["slice_layer"]), -1),
                "raw_features": features,
                "box_features": item["box_features"],
                "classes": item["classes"],
                "regmax": regmax,
                "expected_regmax": regmaxes[len(levels)] if len(levels) < len(regmaxes) else None,
                "centers": centers[len(levels)] if len(levels) < len(centers) else [float(i) for i in range(regmax)],
            }
        )

    levels.sort(key=lambda row: row["stride"])
    for idx, level in enumerate(levels):
        level["level_index"] = idx
        if idx < len(regmaxes):
            level["expected_regmax"] = regmaxes[idx]
            level["centers"] = centers[idx]
    return levels


def validate_contract(levels: Sequence[Dict[str, Any]], input_size: int) -> List[str]:
    issues: List[str] = []
    if len(levels) != 3:
        issues.append(f"expected 3 per-level slices, found {len(levels)}")
    expected_strides = [8, 16, 32]
    actual_strides = [int(level["stride"]) for level in levels]
    if actual_strides != expected_strides:
        issues.append(f"expected strides {expected_strides}, found {actual_strides}")
    total_anchors = sum(int(level["anchors"]) for level in levels)
    expected_anchors = sum((input_size // stride) ** 2 for stride in expected_strides)
    if total_anchors != expected_anchors:
        issues.append(f"expected {expected_anchors} anchors, found {total_anchors}")
    for level in levels:
        if int(level["regmax"]) != int(level.get("expected_regmax") or -1):
            issues.append(f"{level['level']} regmax mismatch: got {level['regmax']}, expected {level.get('expected_regmax')}")
        if not level["box_blob"] or not level["cls_blob"]:
            issues.append(f"{level['level']} missing box/cls blob")
    return issues


def write_csv(path: Path, levels: Sequence[Dict[str, Any]]) -> None:
    fields = [
        "level_index",
        "level",
        "stride",
        "grid",
        "anchors",
        "raw_blob",
        "box_blob",
        "cls_blob",
        "cls_sigmoid_blob",
        "raw_features",
        "box_features",
        "classes",
        "regmax",
        "expected_regmax",
        "slice_layer",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(levels)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 Per-Level Tail Contract",
        "",
        f"Updated: {report['timestamp']}",
        "",
        f"- Param: `{report['param']}`",
        f"- Input size: `{report['input_size']}`",
        f"- Output blobs: `{', '.join(report['output_blobs'])}`",
        f"- Status: `{report['status']}`",
        "",
        "## Per-Level Raw Tail",
        "",
        "| Level | Stride | Grid | Anchors | Raw | Box logits | Class logits | Class sigmoid | RegMax |",
        "|---|---:|---|---:|---|---|---|---|---:|",
    ]
    for level in report["levels"]:
        grid = "x".join(str(x) for x in level["grid"])
        lines.append(
            f"| {level['level']} | {level['stride']} | {grid} | {level['anchors']} | "
            f"`{level['raw_blob']}` | `{level['box_blob']}` | `{level['cls_blob']}` | "
            f"`{level['cls_sigmoid_blob']}` | {level['regmax']} |"
        )
    lines.extend(["", "## Gate", ""])
    if report["issues"]:
        lines.append("Contract issues:")
        lines.extend(f"- {issue}" for issue in report["issues"])
    else:
        lines.append("- Three raw box/class levels identified.")
        lines.append(f"- Candidate count matches `{report['candidate_count']}`.")
        lines.append("- This contract can drive `perlevel_tail_fast` decoding.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    param = Path(args.param)
    layers = read_layers(param)
    _, consumers = producer_maps(layers)
    levels = build_levels(args, layers)
    issues = validate_contract(levels, args.input_size)
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": str(param),
        "input_size": args.input_size,
        "regmaxes": parse_ints(args.regmaxes),
        "rp_ranges": parse_floats(args.rp_ranges),
        "levels": levels,
        "candidate_count": sum(int(level["anchors"]) for level in levels),
        "output_blobs": output_blobs(layers, consumers),
        "issues": issues,
        "status": "ready" if not issues else "needs_attention",
        "json_path": args.json,
        "csv_path": args.csv,
        "md_path": args.md,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), levels)
    write_md(Path(args.md), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

