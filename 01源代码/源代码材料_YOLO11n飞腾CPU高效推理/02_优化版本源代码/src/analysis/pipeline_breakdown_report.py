from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from src.common.metrics import append_csv, latency_summary, now_id, write_json


STAGE_FIELDS = ["decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "draw_ms", "total_ms"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-frame pipeline stage timing")
    parser.add_argument("--csv", default="results/raw_csv/video_benchmark_real_final.csv")
    parser.add_argument("--fallback-csv", default="results/raw_csv/video_benchmark_real.csv")
    parser.add_argument("--json", default="results/json/pipeline_stage_breakdown.json")
    parser.add_argument("--out-csv", default="results/raw_csv/pipeline_stage_breakdown.csv")
    parser.add_argument("--md", default="docs/report/pipeline_bottleneck_analysis.md")
    return parser.parse_args()


def to_float(value: Any) -> float:
    try:
        if value == "" or value is None:
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def extract_note(notes: str, key: str) -> str:
    prefix = f"{key}="
    for part in str(notes or "").split(";"):
        part = part.strip()
        if part.startswith(prefix):
            return part[len(prefix) :]
    return ""


def infer_candidate(row: Dict[str, str]) -> str:
    candidate = extract_note(row.get("notes", ""), "candidate")
    if candidate:
        return candidate
    model = row.get("model", "")
    engine = row.get("engine", "")
    if "yolo11n_640_static" in model:
        return "yolo11n_ort_int8"
    if "yolo11n_640.onnx" in model or ("yolo11n" in model and "ort" in engine):
        return "yolo11n_ort_fp32"
    if "legacy_small_model_640.onnx" in model or ("legacy_small_model" in model and "ort" in engine):
        return "legacy_small_model_ort_fp32"
    if "yolo11n_ultralytics_ncnn_model" in model:
        return "yolo11n_ncnn_fp32"
    if "legacy_small_model_ultralytics_ncnn_model" in model:
        return "legacy_small_model_ncnn_fp32"
    if "yolo11n.pt" in model:
        return "yolo11n_pytorch_fp32"
    if "legacy_small_model.pt" in model:
        return "legacy_small_model_pytorch_fp32"
    return Path(model).stem or "unknown"


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choose_input(path: Path, fallback: Path) -> Path:
    if path.exists():
        return path
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"no input CSV found: {path} or {fallback}")


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return statistics.mean(vals) if vals else 0.0


def summarize_group(rows: List[Dict[str, str]], key: Tuple[str, str, str]) -> Dict[str, Any]:
    candidate, engine, threads = key
    stage_values = {field: [to_float(r.get(field)) for r in rows] for field in STAGE_FIELDS}
    total_summary = latency_summary(stage_values["total_ms"])
    total_mean = total_summary["mean"]
    stage_means = {field: mean(values) for field, values in stage_values.items()}
    observed_stages = sum(stage_means[field] for field in ["decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "draw_ms"])
    unobserved = max(0.0, total_mean - observed_stages)
    shares = {
        field.replace("_ms", "_share"): (stage_means[field] / total_mean if total_mean > 0 else 0.0)
        for field in STAGE_FIELDS
        if field != "total_ms"
    }
    shares["unobserved_share"] = unobserved / total_mean if total_mean > 0 else 0.0
    return {
        "candidate": candidate,
        "engine": engine,
        "threads": int(threads) if str(threads).isdigit() else threads,
        "frames": len(rows),
        "mean_total_ms": total_mean,
        "p50_total_ms": total_summary["p50"],
        "p95_total_ms": total_summary["p95"],
        "fps": 1000.0 / total_mean if total_mean > 0 else 0.0,
        "decode_ms": stage_means["decode_ms"],
        "preprocess_ms": stage_means["preprocess_ms"],
        "inference_ms": stage_means["inference_ms"],
        "postprocess_ms": stage_means["postprocess_ms"],
        "draw_ms": stage_means["draw_ms"],
        "unobserved_ms": unobserved,
        **shares,
        "observability_note": (
            "NCNN/PyTorch rows use the Ultralytics wrapper, so preprocess and postprocess are included in inference_ms."
            if "ncnn" in engine or "pytorch" in engine
            else "ORT rows expose preprocess, inference, postprocess, and draw separately."
        ),
    }


def write_markdown(path: Path, source_csv: Path, rows: List[Dict[str, Any]]) -> None:
    lines = [
        "# Pipeline Bottleneck Analysis",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        f"- Source CSV: `{source_csv}`",
        "- Stage timing is computed from per-frame rows produced by `src/pipeline/video_pipeline.py`.",
        "- NCNN and PyTorch rows use the Ultralytics wrapper, so their preprocess/postprocess work is included in `inference_ms`.",
        "",
        "## Stage Summary",
        "",
        "| Candidate | Engine | Threads | Frames | Total ms | FPS | Decode | Preprocess | Inference | Postprocess | Draw | Unobserved |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda r: (str(r["candidate"]), int(r["threads"]) if str(r["threads"]).isdigit() else 0)):
        lines.append(
            f"| {row['candidate']} | {row['engine']} | {row['threads']} | {row['frames']} | "
            f"{row['mean_total_ms']:.2f} | {row['fps']:.2f} | {row['decode_ms']:.2f} | "
            f"{row['preprocess_ms']:.2f} | {row['inference_ms']:.2f} | {row['postprocess_ms']:.2f} | "
            f"{row['draw_ms']:.2f} | {row['unobserved_ms']:.2f} |"
        )
    if rows:
        fastest = min(rows, key=lambda r: float(r["mean_total_ms"]))
        lines.extend(
            [
                "",
                "## Bottleneck Readout",
                "",
                f"- Fastest observed pipeline row: `{fastest['candidate']}` with threads={fastest['threads']}, "
                f"{fastest['mean_total_ms']:.2f} ms/frame ({fastest['fps']:.2f} FPS).",
                "- For ORT, the separately visible bottleneck is usually model inference plus Python/Numpy postprocess.",
                "- For NCNN, the wrapper-level `inference_ms` is the end-to-end model call and should be interpreted as a fused engine cost.",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_csv = choose_input(Path(args.csv), Path(args.fallback_csv))
    rows = read_rows(source_csv)
    frame_rows = [r for r in rows if str(r.get("engine", "")).endswith("_pipeline") and to_float(r.get("total_ms")) > 0]
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in frame_rows:
        grouped[(infer_candidate(row), row.get("engine", ""), row.get("threads", ""))].append(row)
    summary_rows = [summarize_group(group, key) for key, group in grouped.items()]
    report = {
        "run_id": now_id(),
        "timestamp": time.strftime("%F %T"),
        "source_csv": str(source_csv),
        "frame_rows": len(frame_rows),
        "rows": summary_rows,
    }
    write_json(args.json, report)
    append_csv(
        args.out_csv,
        summary_rows,
        [
            "candidate",
            "engine",
            "threads",
            "frames",
            "mean_total_ms",
            "p50_total_ms",
            "p95_total_ms",
            "fps",
            "decode_ms",
            "preprocess_ms",
            "inference_ms",
            "postprocess_ms",
            "draw_ms",
            "unobserved_ms",
            "observability_note",
        ],
    )
    write_markdown(Path(args.md), source_csv, summary_rows)
    print(f"pipeline breakdown json: {args.json}")
    print(f"pipeline breakdown csv: {args.out_csv}")
    print(f"pipeline breakdown md: {args.md}")


if __name__ == "__main__":
    main()

