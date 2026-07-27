from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.ncnn_param_profile import parse_slice_sizes, read_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit deployable DFL-friendly tail layout options")
    parser.add_argument("--param", default="models/ncnn/d3/d3_perlevel_all12_detectcal_clean_img576_ncnn_model/model.ncnn.param")
    parser.add_argument("--layout-summary", default="results/json/dfl_deploy_layout_probe_rerun_summary.json")
    parser.add_argument("--classes", type=int, default=80)
    parser.add_argument("--json", default="results/json/dfl_deploy_tail_layout_audit.json")
    parser.add_argument("--md", default="docs/report/dfl_deploy_tail_layout_audit.md")
    return parser.parse_args()


def int_param(params: Dict[str, str], key: str, fallback: int = 0) -> int:
    try:
        return int(float(params.get(key, fallback)))
    except Exception:
        return fallback


def producer_consumer_maps(layers: Sequence[Dict[str, Any]]) -> tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    producers: Dict[str, Dict[str, Any]] = {}
    consumers: Dict[str, List[Dict[str, Any]]] = {}
    for layer in layers:
        for top in layer["tops"]:
            producers[str(top)] = layer
        for bottom in layer["bottoms"]:
            consumers.setdefault(str(bottom), []).append(layer)
    return producers, consumers


def find_first_consumer(consumers: Dict[str, List[Dict[str, Any]]], blob: str, layer_type: str) -> Dict[str, Any] | None:
    for layer in consumers.get(blob, []):
        if layer["type"] == layer_type:
            return layer
    return None


def audit_levels(layers: Sequence[Dict[str, Any]], classes: int) -> List[Dict[str, Any]]:
    producers, consumers = producer_consumer_maps(layers)
    rows: List[Dict[str, Any]] = []
    for layer in layers:
        if layer["type"] != "Slice" or len(layer["bottoms"]) != 1 or len(layer["tops"]) != 2:
            continue
        sizes = parse_slice_sizes(layer.get("params", {}))
        axis = int_param(layer.get("params", {}), "1", -1)
        if axis != 0 or len(sizes) != 2 or sizes[1] != classes or sizes[0] % 4 != 0:
            continue
        raw_blob = str(layer["bottoms"][0])
        raw_producer = producers.get(raw_blob, {})
        anchors = int_param(raw_producer.get("params", {}), "0", 0)
        if anchors <= 0:
            continue
        box_blob = str(layer["tops"][0])
        cls_blob = str(layer["tops"][1])
        reshape = find_first_consumer(consumers, box_blob, "Reshape")
        permute = find_first_consumer(consumers, reshape["tops"][0], "Permute") if reshape else None
        softmax = find_first_consumer(consumers, permute["tops"][0], "Softmax") if permute else None
        cls_sigmoid = find_first_consumer(consumers, cls_blob, "Sigmoid")
        rows.append(
            {
                "slice_layer": layer["name"],
                "raw_blob": raw_blob,
                "raw_producer": raw_producer.get("name", ""),
                "anchors": anchors,
                "box_blob": box_blob,
                "cls_blob": cls_blob,
                "box_features": sizes[0],
                "regmax": sizes[0] // 4,
                "cls_sigmoid_blob": cls_sigmoid["tops"][0] if cls_sigmoid else "",
                "reshape_layer": reshape["name"] if reshape else "",
                "reshape_blob": reshape["tops"][0] if reshape else "",
                "reshape_params": reshape.get("params", {}) if reshape else {},
                "permute_layer": permute["name"] if permute else "",
                "permute_blob": permute["tops"][0] if permute else "",
                "softmax_layer": softmax["name"] if softmax else "",
                "softmax_blob": softmax["tops"][0] if softmax else "",
            }
        )
    rows.sort(key=lambda row: int(row["anchors"]), reverse=True)
    return rows


def load_layout_summary(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_layout(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = summary.get("rows", []) if isinstance(summary, dict) else []
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "label": row.get("label", ""),
                "box_outputs": row.get("box_outputs", ""),
                "shape": row.get("output_shape", ""),
                "dfl_layout": row.get("dfl_layout", ""),
                "inference_ms": float(row.get("inference_ms", 0.0) or 0.0),
                "decode_ms": float(row.get("decode_ms", 0.0) or 0.0),
                "total_ms": float(row.get("total_ms", 0.0) or 0.0),
                "total_speedup_vs_baseline": float(row.get("total_speedup_vs_baseline", 0.0) or 0.0),
                "match_ratio": float(row.get("match_ratio", 0.0) or 0.0),
                "mean_iou": float(row.get("mean_iou", 0.0) or 0.0),
                "decision": row.get("decision", ""),
            }
        )
    return out


def decide(levels: Sequence[Dict[str, Any]], layout_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    raw = next((row for row in layout_rows if str(row.get("label", "")).startswith("raw")), None)
    best = min(layout_rows, key=lambda row: row["total_ms"]) if layout_rows else None
    reshape = next((row for row in layout_rows if str(row.get("label", "")).startswith("reshape")), None)
    permuted = next((row for row in layout_rows if str(row.get("label", "")).startswith("permuted")), None)
    raw_is_best = bool(raw and best and raw["label"] == best["label"])
    all_levels_have_reshape_path = all(level.get("reshape_blob") and level.get("permute_blob") for level in levels)
    if raw_is_best:
        decision = "raw_zero_copy_stays_default"
        next_action = "do_not_pursue_param_output_layout; require_head_export_physical_layout_or_move_to_tail_fusion"
    elif best and best.get("total_speedup_vs_baseline", 0.0) >= 1.01:
        decision = "layout_candidate_needs_export_and_coco_gate"
        next_action = "prototype_head_export_physical_layout"
    else:
        decision = "no_deployable_layout_gain"
        next_action = "move_to_tail_fusion_or_tilelocal_preprocess"
    return {
        "decision": decision,
        "next_action": next_action,
        "raw_is_best": raw_is_best,
        "all_levels_have_reshape_path": all_levels_have_reshape_path,
        "raw": raw,
        "best": best,
        "reshape": reshape,
        "permuted": permuted,
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# DFL Deploy-Tail Layout Audit",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Purpose",
        "",
        "Decide whether the next hardware-deep branch should keep pursuing a deployable DFL-friendly tail layout, or move to another optimization target.",
        "",
        "## Static Graph Finding",
        "",
        "| Level | Raw blob | Box logits | Reshape blob | Permute blob | Softmax blob | Class logits | Class sigmoid | RegMax |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for idx, level in enumerate(report["levels"]):
        lines.append(
            f"| P{idx + 3} | `{level['raw_blob']}` | `{level['box_blob']}` | `{level['reshape_blob']}` | "
            f"`{level['permute_blob']}` | `{level['softmax_blob']}` | `{level['cls_blob']}` | "
            f"`{level['cls_sigmoid_blob']}` | {level['regmax']} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The native runner already consumes the raw box logits before the graph-side `Reshape -> Permute -> Softmax` decode subgraph.",
            "- A param-only switch to `reshape_blob` or `permute_blob` forces extra NCNN layers into the extraction path.",
            "- Therefore, a real deployable layout gain requires changing the model head/export physical output contract, not merely selecting an intermediate NCNN blob.",
            "",
            "## Current-Code Layout Probe",
            "",
            "| Case | Box outputs | Shape | Inference ms | Decode ms | Total ms | Total speedup | Match | Mean IoU | Decision |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["layout_rows"]:
        lines.append(
            f"| `{row['label']}` | `{row['box_outputs']}` | `{row['shape']}` | "
            f"{row['inference_ms']:.6f} | {row['decode_ms']:.6f} | {row['total_ms']:.6f} | "
            f"{row['total_speedup_vs_baseline']:.4f}x | {row['match_ratio']:.4f} | {row['mean_iou']:.6f} | `{row['decision']}` |"
        )
    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{decision['decision']}`.",
            f"- Next action: `{decision['next_action']}`.",
            f"- Raw layout is current best: `{decision['raw_is_best']}`.",
            "",
            "## Engineering Rule",
            "",
            "Do not spend another round on runtime raw2d reinterpretation or param-only intermediate output extraction. Both have now been tested. The only layout path worth revisiting is a true head/export change that emits the target physical memory order as final logits without NCNN-side reshape or permute work.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    levels = audit_levels(read_layers(Path(args.param)), args.classes)
    layout_summary = load_layout_summary(Path(args.layout_summary))
    layout_rows = summarize_layout(layout_summary)
    decision = decide(levels, layout_rows)
    report = {
        "timestamp": time.strftime("%F %T"),
        "param": args.param,
        "layout_summary": args.layout_summary,
        "levels": levels,
        "layout_rows": layout_rows,
        "decision": decision,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"deploy-tail layout audit json: {args.json}")
    print(f"deploy-tail layout audit md: {args.md}")
    print(f"decision: {decision['decision']}")
    print(f"next_action: {decision['next_action']}")


if __name__ == "__main__":
    main()

