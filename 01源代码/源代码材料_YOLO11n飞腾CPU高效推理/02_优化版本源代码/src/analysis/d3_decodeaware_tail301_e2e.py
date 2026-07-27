from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_MODELS: List[Dict[str, str]] = [
    {
        "name": "yolo11n_576_baseline",
        "dir": "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model",
        "dfl_regmax": "0",
        "dfl_rp_range": "0",
        "dfl_centers": "",
    },
    {
        "name": "drp12b_train10k_e20ft50",
        "dir": "models/ncnn/d3_trained_regmax/d3_drp_regmax12_rp15_img576_train10k_e20ft50_val1000_ncnn_model",
        "dfl_regmax": "12",
        "dfl_rp_range": "15",
        "dfl_centers": "",
    },
    {
        "name": "decodeaware9_ft20",
        "dir": "models/ncnn/d3_trained_regmax/d3_decodeaware9_ft20_img576_ncnn_model",
        "dfl_regmax": "12",
        "dfl_rp_range": "0",
        "dfl_centers": "",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate RegMax-aware tail301_fast for D3 DecodeAware models")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_tensor_e2e")
    parser.add_argument("--input-bin", default="results/ablation/ncnn_video_input_tensors_img576.bin")
    parser.add_argument("--meta-json", default="results/json/ncnn_video_input_tensors_img576.json")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-keep", type=int, default=300)
    parser.add_argument("--json", default="results/json/d3_decodeaware_tail301_e2e.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_decodeaware_tail301_e2e.csv")
    parser.add_argument("--md", default="docs/report/d3_decodeaware_tail301_e2e.md")
    return parser.parse_args()


def timing(row: Dict[str, Any], name: str, field: str = "mean_ms") -> float:
    return float(row.get("timing", {}).get(name, {}).get(field, 0.0) or 0.0)


def run_profile(args: argparse.Namespace, model: Dict[str, str], profile: str) -> Dict[str, Any]:
    model_dir = Path(model["dir"])
    param = model_dir / "model.ncnn.param"
    bin_path = model_dir / "model.ncnn.bin"
    if not param.exists() or not bin_path.exists():
        raise FileNotFoundError(f"missing NCNN model files under {model_dir}")
    command = [
        args.runner,
        "--param",
        str(param),
        "--bin",
        str(bin_path),
        "--input-bin",
        args.input_bin,
        "--meta-json",
        args.meta_json,
        "--output-profile",
        profile,
        "--dfl-layout",
        "coord_bin",
        "--dfl-regmax",
        model["dfl_regmax"],
        "--dfl-rp-range",
        model["dfl_rp_range"],
        "--input-size",
        str(args.imgsz),
        "--threads",
        str(args.threads),
        "--packing",
        str(args.packing),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--max-keep",
        str(args.max_keep),
    ]
    if model["dfl_centers"]:
        command.extend(["--dfl-centers", model["dfl_centers"]])
    raw = subprocess.check_output(command, text=True)
    data = json.loads(raw)
    data.update(
        {
            "name": model["name"],
            "model_dir": model["dir"],
            "profile": profile,
            "command": " ".join(command),
            "inference_mean_ms": timing(data, "inference"),
            "decode_mean_ms": timing(data, "decode"),
            "nms_mean_ms": timing(data, "nms"),
            "postprocess_mean_ms": timing(data, "postprocess"),
            "total_mean_ms": timing(data, "total"),
            "total_p95_ms": timing(data, "total", "p95_ms"),
        }
    )
    return data


def summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["name"]), {})[str(row["profile"])] = row

    summary: List[Dict[str, Any]] = []
    for name, profiles in by_model.items():
        out0 = profiles.get("out0_baseline", {})
        tail = profiles.get("tail301_fast", {})
        out0_total = float(out0.get("total_mean_ms", 0.0) or 0.0)
        tail_total = float(tail.get("total_mean_ms", 0.0) or 0.0)
        out0_post = float(out0.get("postprocess_mean_ms", 0.0) or 0.0)
        tail_post = float(tail.get("postprocess_mean_ms", 0.0) or 0.0)
        summary.append(
            {
                "name": name,
                "out0_total_ms": out0_total,
                "tail301_total_ms": tail_total,
                "total_speedup": out0_total / tail_total if tail_total > 0.0 else 0.0,
                "total_reduction_pct": (out0_total - tail_total) / out0_total * 100.0 if out0_total > 0.0 else 0.0,
                "out0_post_ms": out0_post,
                "tail301_post_ms": tail_post,
                "post_speedup": out0_post / tail_post if tail_post > 0.0 else 0.0,
                "post_reduction_pct": (out0_post - tail_post) / out0_post * 100.0 if out0_post > 0.0 else 0.0,
                "out0_shape": out0.get("output_shape", []),
                "tail301_shape": tail.get("output_shape", []),
                "tail301_regmax": tail.get("dfl_effective_regmax", 0),
                "tail301_centers": tail.get("dfl_effective_centers", []),
                "tail301_mean_candidates": tail.get("mean_candidates", 0.0),
                "tail301_mean_kept": tail.get("mean_kept", 0.0),
            }
        )
    return summary


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "name",
        "out0_total_ms",
        "tail301_total_ms",
        "total_speedup",
        "total_reduction_pct",
        "out0_post_ms",
        "tail301_post_ms",
        "post_speedup",
        "post_reduction_pct",
        "out0_shape",
        "tail301_shape",
        "tail301_regmax",
        "tail301_centers",
        "tail301_mean_candidates",
        "tail301_mean_kept",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["out0_shape"] = json.dumps(out.get("out0_shape", []))
            out["tail301_shape"] = json.dumps(out.get("tail301_shape", []))
            out["tail301_centers"] = json.dumps(out.get("tail301_centers", []))
            writer.writerow(out)


def fmt(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 DecodeAware RegMax-Aware Tail301 E2E",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Runner: `{report['config']['runner']}`",
        f"- Input tensors: `{report['config']['input_bin']}`",
        f"- Metadata: `{report['config']['meta_json']}`",
        f"- Input size: `{report['config']['imgsz']}`",
        f"- Threads / packing: `{report['config']['threads']}` / `{report['config']['packing']}`",
        f"- Warmup / runs: `{report['config']['warmup']}` / `{report['config']['runs']}`",
        "",
        "## Summary",
        "",
        "| Model | out0 total ms | tail301 total ms | Total gain | out0 post ms | tail301 post ms | Post gain | RegMax | Centers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["summary"]:
        centers = " ".join(fmt(v, 3).rstrip("0").rstrip(".") for v in row.get("tail301_centers", []))
        lines.append(
            f"| `{row['name']}` | {fmt(row['out0_total_ms'])} | {fmt(row['tail301_total_ms'])} | "
            f"{fmt(row['total_reduction_pct'], 2)}% | {fmt(row['out0_post_ms'])} | "
            f"{fmt(row['tail301_post_ms'])} | {fmt(row['post_reduction_pct'], 2)}% | "
            f"{row['tail301_regmax']} | `{centers}` |"
        )
    lines.extend(
        [
            "",
            "## Decision Rule",
            "",
            "- `tail301_fast` is considered integrated for DecodeAware9 if the runner extracts blob `301`, reports RegMax `12`, uses centers matching the exported NCNN decode subgraph, and improves tensor total time versus `out0_baseline`.",
            "- Current NCNN export consistency testing shows graph-compatible linear centers `0..11`; the training-time DecodeAware center hypothesis remains an audit variant unless the export graph is changed.",
            "- This is a tensor E2E gate. Full-video E2E should be rerun after the tensor gate passes.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for model in DEFAULT_MODELS:
        rows.append(run_profile(args, model, "out0_baseline"))
        rows.append(run_profile(args, model, "tail301_fast"))
    report = {
        "timestamp": time.strftime("%F %T"),
        "config": vars(args),
        "models": DEFAULT_MODELS,
        "runs": rows,
        "summary": summarize(rows),
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), report["summary"])
    write_md(Path(args.md), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

