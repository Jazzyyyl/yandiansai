from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


DEFAULT_MODELS = [
    (
        "yolo11n_576_baseline",
        "models/ncnn/size_specific/yolo11n_576_ultralytics_ncnn_model",
    ),
    (
        "drp12b_train10k_e20ft50",
        "models/ncnn/d3_trained_regmax/d3_drp_regmax12_rp15_img576_train10k_e20ft50_val1000_ncnn_model",
    ),
    (
        "decodeaware9_ft20",
        "models/ncnn/d3_trained_regmax/d3_decodeaware9_ft20_img576_ncnn_model",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark D3 DecodeAware9 against Phytium NCNN baselines")
    parser.add_argument("--runner", default="build/ncnn_runner/ncnn_infer_bench")
    parser.add_argument("--model", action="append", default=[], help="name=path/to/ncnn_model_dir")
    parser.add_argument("--imgsz", type=int, default=576)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--packing", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", default="results/json/d3_decodeaware_phytium_latency.json")
    parser.add_argument("--csv", default="results/raw_csv/d3_decodeaware_phytium_latency.csv")
    parser.add_argument("--md", default="docs/report/d3_decodeaware_phytium_latency.md")
    return parser.parse_args()


def model_specs(raw: List[str]) -> List[tuple[str, str]]:
    if not raw:
        return DEFAULT_MODELS
    specs: List[tuple[str, str]] = []
    for item in raw:
        if "=" not in item:
            raise ValueError(f"--model must be name=dir, got: {item}")
        name, path = item.split("=", 1)
        specs.append((name.strip(), path.strip()))
    return specs


def parse_runner_json(stdout: str) -> Dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end < start:
        raise ValueError(stdout[-1000:])
    return json.loads(stdout[start : end + 1])


def run_one(args: argparse.Namespace, name: str, model_dir: Path, repeat: int) -> Dict[str, Any]:
    param = model_dir / "model.ncnn.param"
    bin_path = model_dir / "model.ncnn.bin"
    if not param.exists() or not bin_path.exists():
        raise FileNotFoundError(f"missing NCNN model files under {model_dir}")
    cmd = [
        args.runner,
        "--param",
        str(param),
        "--bin",
        str(bin_path),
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
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True, check=True)
    data = parse_runner_json(completed.stdout)
    data.update(
        {
            "name": name,
            "model_dir": str(model_dir),
            "repeat": repeat,
            "command": " ".join(cmd),
        }
    )
    return data


def avg(rows: List[Dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return mean(values) if values else 0.0


def summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["name"]), []).append(row)

    base = avg(grouped.get("yolo11n_576_baseline", []), "mean_ms")
    drp = avg(grouped.get("drp12b_train10k_e20ft50", []), "mean_ms")
    summary: List[Dict[str, Any]] = []
    for name, items in grouped.items():
        mean_ms = avg(items, "mean_ms")
        item = {
            "name": name,
            "repeats": len(items),
            "mean_ms_avg": mean_ms,
            "p50_ms_avg": avg(items, "p50_ms"),
            "p95_ms_avg": avg(items, "p95_ms"),
            "fps_avg": avg(items, "fps_mean"),
            "min_ms_best": min(float(row["min_ms"]) for row in items),
            "max_ms_worst": max(float(row["max_ms"]) for row in items),
            "speedup_vs_yolo11n_576": base / mean_ms if base > 0 and mean_ms > 0 else 0.0,
            "latency_reduction_vs_yolo11n_576": (base - mean_ms) / base if base > 0 else 0.0,
            "speedup_vs_drp12b": drp / mean_ms if drp > 0 and mean_ms > 0 else 0.0,
            "latency_reduction_vs_drp12b": (drp - mean_ms) / drp if drp > 0 else 0.0,
            "output_shape": items[-1].get("output_shape", []),
            "model_dir": items[-1].get("model_dir", ""),
        }
        summary.append(item)
    return summary


def write_csv(path: Path, summary: List[Dict[str, Any]]) -> None:
    fields = [
        "name",
        "repeats",
        "mean_ms_avg",
        "p50_ms_avg",
        "p95_ms_avg",
        "fps_avg",
        "min_ms_best",
        "max_ms_worst",
        "speedup_vs_yolo11n_576",
        "latency_reduction_vs_yolo11n_576",
        "speedup_vs_drp12b",
        "latency_reduction_vs_drp12b",
        "output_shape",
        "model_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in summary:
            out = dict(row)
            out["output_shape"] = json.dumps(out["output_shape"])
            writer.writerow(out)


def fmt(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def write_md(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# D3 DecodeAware Phytium Latency",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Runner: `{report['config']['runner']}`",
        f"- Input size: `{report['config']['imgsz']}`",
        f"- Threads: `{report['config']['threads']}`",
        f"- Packing: `{report['config']['packing']}`",
        f"- Warmup / runs / repeats: `{report['config']['warmup']} / {report['config']['runs']} / {report['config']['repeats']}`",
        "",
        "## Summary",
        "",
        "| Model | Mean ms | P50 ms | P95 ms | FPS | Speedup vs YOLO11n-576 | Delta vs DRP12B |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["summary"]:
        lines.append(
            f"| `{row['name']}` | {fmt(row['mean_ms_avg'])} | {fmt(row['p50_ms_avg'])} | "
            f"{fmt(row['p95_ms_avg'])} | {fmt(row['fps_avg'])} | "
            f"{fmt(row['speedup_vs_yolo11n_576'])}x | {fmt(row['latency_reduction_vs_drp12b'] * 100, 2)}% |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `decodeaware9_ft20` should be promoted only if it keeps the COCO accuracy gain while staying at or below the DRP12B latency envelope.",
            "- A negative `Delta vs DRP12B` means slower than the existing DRP12B latency baseline.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for name, model_dir in model_specs(args.model):
        for repeat in range(1, args.repeats + 1):
            rows.append(run_one(args, name, Path(model_dir), repeat))
    summary = summarize(rows)
    report = {
        "timestamp": time.strftime("%F %T"),
        "config": vars(args),
        "summary": summary,
        "runs": rows,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), summary)
    write_md(Path(args.md), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

