from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from src.common.metrics import (
    append_csv,
    environment_snapshot,
    latency_summary,
    model_size_mb,
    now_id,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch/Ultralytics YOLO CPU benchmark")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", "--iters", type=int, default=10)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--csv", default="results/raw_csv/pytorch_benchmark.csv")
    parser.add_argument("--json", default="results/json/pytorch_benchmark.json")
    parser.add_argument("--engine", default="pytorch_ultralytics")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--save-annotated", default="")
    return parser.parse_args()


def set_threads(threads: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(threads))
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, threads)))
    except RuntimeError:
        pass


def default_source() -> str:
    from ultralytics.utils import ASSETS

    return str(Path(ASSETS) / "bus.jpg")


def main() -> None:
    args = parse_args()
    set_threads(args.threads)

    import psutil
    import torch
    import ultralytics
    from ultralytics import YOLO

    run_id = now_id()
    source = args.source or default_source()
    model_path = Path(args.model)
    model = YOLO(str(model_path))
    model.to("cpu")

    for _ in range(args.warmup):
        model.predict(source=source, imgsz=args.imgsz, device="cpu", conf=args.conf, verbose=False)

    rows: List[Dict[str, Any]] = []
    total_ms_values: List[float] = []
    infer_ms_values: List[float] = []
    last_result = None
    proc = psutil.Process()
    peak_mem = 0.0

    for i in range(args.runs):
        t0 = time.perf_counter()
        results = model.predict(source=source, imgsz=args.imgsz, device="cpu", conf=args.conf, verbose=False)
        total_ms = (time.perf_counter() - t0) * 1000.0
        last_result = results[0]
        speed = dict(last_result.speed)
        infer_ms = float(speed.get("inference", 0.0))
        total_ms_values.append(total_ms)
        infer_ms_values.append(infer_ms)
        peak_mem = max(peak_mem, proc.memory_info().rss / (1024 * 1024))
        rows.append(
            {
                "run_id": run_id,
                "timestamp": time.strftime("%F %T"),
                "model": str(model_path),
                "engine": args.engine,
                "precision": args.precision,
                "input_size": args.imgsz,
                "source": source,
                "threads": args.threads,
                "affinity": "",
                "warmup": args.warmup,
                "iterations": args.runs,
                "decode_ms": 0.0,
                "preprocess_ms": float(speed.get("preprocess", 0.0)),
                "inference_ms": infer_ms,
                "postprocess_ms": float(speed.get("postprocess", 0.0)),
                "draw_ms": 0.0,
                "total_ms": total_ms,
                "fps": 1000.0 / total_ms if total_ms > 0 else 0.0,
                "model_size_mb": model_size_mb(model_path),
                "peak_mem_mb": round(peak_mem, 3),
                "notes": f"iter={i}",
            }
        )

    append_csv(args.csv, rows)
    total = latency_summary(total_ms_values)
    infer = latency_summary(infer_ms_values)

    detections = []
    if last_result is not None and last_result.boxes is not None:
        for box in last_result.boxes:
            cls_id = int(box.cls.item())
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": model.names.get(cls_id, str(cls_id)),
                    "confidence": float(box.conf.item()),
                    "xyxy": [float(x) for x in box.xyxy[0].tolist()],
                }
            )

    if args.save_annotated and last_result is not None:
        Path(args.save_annotated).parent.mkdir(parents=True, exist_ok=True)
        last_result.save(filename=args.save_annotated)

    env = environment_snapshot()
    env.update(
        {
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda": torch.cuda.is_available(),
        }
    )
    report = {
        "run_id": run_id,
        "model": str(model_path),
        "source": source,
        "engine": args.engine,
        "precision": args.precision,
        "imgsz": args.imgsz,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "total_ms": total,
        "inference_ms": infer,
        "fps_mean": 1000.0 / total["mean"] if total["mean"] else 0.0,
        "detections": detections,
        "environment": env,
    }
    write_json(args.json, report)
    print(f"wrote csv: {args.csv}")
    print(f"wrote json: {args.json}")
    print(f"mean: {total['mean']:.2f} ms/image, fps: {report['fps_mean']:.2f}")


if __name__ == "__main__":
    main()

