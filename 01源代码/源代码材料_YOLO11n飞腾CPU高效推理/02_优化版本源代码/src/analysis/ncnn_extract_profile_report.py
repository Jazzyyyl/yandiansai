from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and summarize NCNN per-top cumulative extraction profiling")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_extract_profile")
    parser.add_argument("--param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--input-bin", default="results/ablation/ncnn_video_input_tensors.bin")
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--input-limit", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--extract-type", type=int, default=1)
    parser.add_argument("--max-layers", type=int, default=0)
    parser.add_argument("--static-profile", default="results/json/ncnn_param_profile_yolo11n.json")
    parser.add_argument("--json", default="results/json/ncnn_extract_profile_yolo11n_640.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_extract_profile_yolo11n_640.csv")
    parser.add_argument("--md", default="docs/report/ncnn_source_level_profile.md")
    return parser.parse_args()


def run_profile(args: argparse.Namespace) -> Dict[str, Any]:
    command = [
        args.runner,
        "--param",
        args.param,
        "--bin",
        args.bin,
        "--input-size",
        str(args.input_size),
        "--input-limit",
        str(args.input_limit),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--extract-type",
        str(args.extract_type),
        "--max-layers",
        str(args.max_layers),
    ]
    if args.input_bin:
        command.extend(["--input-bin", args.input_bin])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data["command"] = " ".join(command)
    return data


def load_static_profile(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    return {str(row.get("name", "")): row for row in rows}


def annotate_rows(rows: List[Dict[str, Any]], static_by_name: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_layer: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        idx = int(row.get("layer_index", -1))
        by_layer.setdefault(idx, row)

    cumulative_by_layer = {
        int(row.get("layer_index", -1)): float(row.get("mean_ms", 0.0) or 0.0)
        for row in rows
        if int(row.get("layer_index", -1)) >= 0
    }

    annotated: List[Dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        layer_name = str(out.get("layer_name", ""))
        static = static_by_name.get(layer_name, {})
        bottom_producers = [int(x) for x in out.get("bottom_producers", []) if int(x) >= 0]
        parent_ms = max((cumulative_by_layer.get(x, 0.0) for x in bottom_producers), default=0.0)
        mean_ms = float(out.get("mean_ms", 0.0) or 0.0)
        approx_self = max(0.0, mean_ms - parent_ms)
        out["approx_self_ms"] = approx_self
        out["parent_cumulative_ms"] = parent_ms
        out["estimated_gmacs"] = float(static.get("estimated_gmacs", 0.0) or 0.0)
        out["weight_mb"] = float(static.get("weight_mb", 0.0) or 0.0)
        out["static_out_w"] = static.get("out_w", "")
        out["static_out_h"] = static.get("out_h", "")
        out["static_out_c"] = static.get("out_c", "")
        annotated.append(out)
    return annotated


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    fields = [
        "layer_index",
        "layer_type",
        "layer_name",
        "target_blob",
        "bottom_names",
        "top_names",
        "bottom_producers",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "approx_self_ms",
        "parent_cumulative_ms",
        "measurements",
        "out_w",
        "out_h",
        "out_c",
        "out_dims",
        "out_elempack",
        "out_elemsize",
        "estimated_gmacs",
        "weight_mb",
        "static_out_w",
        "static_out_h",
        "static_out_c",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ("bottom_names", "top_names", "bottom_producers"):
                out[key] = json.dumps(out.get(key, []), ensure_ascii=False)
            writer.writerow(out)


def top_rows(rows: List[Dict[str, Any]], key: str, n: int = 15) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda r: float(r.get(key, 0.0) or 0.0), reverse=True)[:n]


def sum_by_type(rows: List[Dict[str, Any]], key: str) -> List[Tuple[str, float]]:
    totals: Dict[str, float] = {}
    for row in rows:
        typ = str(row.get("layer_type", ""))
        totals[typ] = totals.get(typ, 0.0) + float(row.get(key, 0.0) or 0.0)
    return sorted(totals.items(), key=lambda item: item[1], reverse=True)


def write_md(path: Path, report: Dict[str, Any], rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    best_cumulative = max(rows, key=lambda r: float(r.get("mean_ms", 0.0) or 0.0)) if rows else {}
    top_self = top_rows(rows, "approx_self_ms", 15)
    lines = [
        "# NCNN Source-Level Profiling Entry",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        "- This is the first executable profiler for direction 1: NCNN source/operator optimization.",
        "- The measurement is `cumulative_extract_per_top_blob`: each row extracts one internal top blob from the model input.",
        "- `approx_self_ms` is computed as current cumulative time minus the max cumulative time of producer bottoms. It is a ranking heuristic, not a replacement for NCNN forward instrumentation.",
        "- The purpose is to select a small set of layers for later source-level insertion, Conv+Swish fusion, and shape-specific kernel tests.",
        "",
        "## Run Configuration",
        "",
        f"- Runner: `{args.runner}`",
        f"- Param: `{args.param}`",
        f"- Input tensors: `{args.input_bin or '<synthetic>'}`",
        f"- Input size / samples: `{args.input_size}` / `{args.input_limit}`",
        f"- Threads / packing: `{args.threads}` / `{args.packing}`",
        f"- Runs / warmup: `{args.runs}` / `{args.warmup}`",
        f"- Extract type: `{args.extract_type}`",
        f"- Command: `{report.get('command', '')}`",
        "",
        "## Hotspot Ranking By Approximate Self Time",
        "",
        "| Rank | Layer | Type | Approx self ms | Cumulative ms | Shape | Elempack | GMACs | Weight MB |",
        "|---:|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for idx, row in enumerate(top_self, 1):
        shape = f"{row.get('out_w')}x{row.get('out_h')}x{row.get('out_c')}"
        lines.append(
            f"| {idx} | `{row.get('layer_name')}` | {row.get('layer_type')} | "
            f"{float(row.get('approx_self_ms', 0.0)):.4f} | {float(row.get('mean_ms', 0.0)):.4f} | "
            f"{shape} | {row.get('out_elempack')} | {float(row.get('estimated_gmacs', 0.0)):.4f} | "
            f"{float(row.get('weight_mb', 0.0)):.3f} |"
        )

    lines.extend(
        [
            "",
            "## Operator Contribution Heuristic",
            "",
            "| Operator | Sum approx self ms |",
            "|---|---:|",
        ]
    )
    for typ, total in sum_by_type(rows, "approx_self_ms"):
        lines.append(f"| {typ} | {total:.4f} |")

    lines.extend(["", "## Decision Gate For Next Experiments", ""])
    if top_self:
        convish = [
            r
            for r in top_self
            if str(r.get("layer_type")) in {"Convolution", "ConvolutionDepthWise", "Swish"}
        ]
        lines.append(
            f"- First candidate layer for source instrumentation: `{top_self[0].get('layer_name')}` "
            f"({top_self[0].get('layer_type')}, approx {float(top_self[0].get('approx_self_ms', 0.0)):.4f} ms)."
        )
        if convish:
            lines.append(
                f"- First Conv/Swish-related candidate: `{convish[0].get('layer_name')}` "
                f"({convish[0].get('layer_type')})."
            )
    if best_cumulative:
        lines.append(
            f"- Max cumulative extract row: `{best_cumulative.get('layer_name')}` at "
            f"{float(best_cumulative.get('mean_ms', 0.0)):.4f} ms."
        )
    lines.extend(
        [
            "- Promote to true source-level instrumentation only after this ranking is stable across 640 and 576 profiles.",
            "- A custom kernel candidate must beat NCNN baseline by at least 1.15x at the isolated layer level before model integration.",
            "",
            "## Artifacts",
            "",
            f"- JSON: `{args.json}`",
            f"- CSV: `{args.csv}`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = run_profile(args)
    static = load_static_profile(Path(args.static_profile))
    rows = annotate_rows(report.get("rows", []), static)
    report["rows"] = rows
    report["timestamp"] = time.strftime("%F %T")
    report["notes"] = [
        "cumulative_extract_per_top_blob is a profiler entry point, not exact per-forward instrumentation",
        "approx_self_ms is a heuristic used to prioritize source-level optimization targets",
    ]
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), report, rows, args)
    print(f"extract profile json: {args.json}")
    print(f"extract profile csv: {args.csv}")
    print(f"extract profile md: {args.md}")


if __name__ == "__main__":
    main()

