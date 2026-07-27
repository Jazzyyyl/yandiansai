from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

from src.common.metrics import append_csv, environment_snapshot, model_size_mb, now_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a YOLO model and persist mAP evidence")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="coco8.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="val")
    parser.add_argument("--project", default="results/val_runs")
    parser.add_argument("--name", default="")
    parser.add_argument("--json", default="results/json/val_map.json")
    parser.add_argument("--csv", default="results/raw_csv/val_map.csv")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def extract_metrics(metrics: Any) -> Dict[str, Any]:
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", {}) or {}
    maps = getattr(box, "maps", []) if box is not None else []
    return {
        "map50": safe_float(getattr(box, "map50", 0.0)),
        "map5095": safe_float(getattr(box, "map", 0.0)),
        "map75": safe_float(getattr(box, "map75", 0.0)),
        "mp": safe_float(getattr(box, "mp", 0.0)),
        "mr": safe_float(getattr(box, "mr", 0.0)),
        "fitness": safe_float(getattr(metrics, "fitness", 0.0)),
        "speed": {str(k): safe_float(v) for k, v in speed.items()},
        "maps": [safe_float(v) for v in maps],
        "save_dir": str(getattr(metrics, "save_dir", "")),
    }


def engine_from_model(path: str) -> str:
    p = Path(path)
    if p.is_dir() and p.name.endswith("_ncnn_model"):
        return "ncnn"
    suffix = p.suffix.lower()
    if suffix == ".pt":
        return "pytorch_ultralytics"
    if suffix == ".onnx":
        return "onnxruntime_cpu"
    return suffix.lstrip(".") or "unknown"


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    run_id = now_id()
    name = args.name or f"val_{Path(args.model).stem}_{run_id}"
    start = time.perf_counter()
    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        project=args.project,
        name=name,
        workers=args.workers,
        verbose=args.verbose,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    values = extract_metrics(metrics)
    values.update(
        {
            "run_id": run_id,
            "model": args.model,
            "data": args.data,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "split": args.split,
            "engine": engine_from_model(args.model),
            "elapsed_ms": elapsed_ms,
            "environment": environment_snapshot(),
        }
    )
    write_json(args.json, values)

    preprocess = values["speed"].get("preprocess", 0.0)
    inference = values["speed"].get("inference", 0.0)
    postprocess = values["speed"].get("postprocess", 0.0)
    total = preprocess + inference + postprocess
    append_csv(
        args.csv,
        [
            {
                "run_id": run_id,
                "timestamp": time.strftime("%F %T"),
                "model": args.model,
                "engine": values["engine"],
                "precision": "model_defined",
                "input_size": args.imgsz,
                "source": args.data,
                "threads": "",
                "affinity": "",
                "warmup": "",
                "iterations": "",
                "decode_ms": 0.0,
                "preprocess_ms": preprocess,
                "inference_ms": inference,
                "postprocess_ms": postprocess,
                "draw_ms": 0.0,
                "total_ms": total,
                "fps": 1000.0 / total if total > 0 else 0.0,
                "p50_ms": "",
                "p95_ms": "",
                "p99_ms": "",
                "map50": values["map50"],
                "map5095": values["map5095"],
                "model_size_mb": model_size_mb(args.model),
                "peak_mem_mb": "",
                "cpu_avg": "",
                "cpu_max": "",
                "notes": f"data={args.data};split={args.split};save_dir={values['save_dir']}",
            }
        ],
    )
    print(f"mAP50: {values['map50']:.4f}")
    print(f"mAP50-95: {values['map5095']:.4f}")
    print(f"wrote json: {args.json}")
    print(f"wrote csv: {args.csv}")


if __name__ == "__main__":
    main()

