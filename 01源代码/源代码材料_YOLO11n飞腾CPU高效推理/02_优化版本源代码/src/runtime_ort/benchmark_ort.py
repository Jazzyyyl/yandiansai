from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

from src.common.image import load_image, nchw_float32_bgr
from src.common.metrics import append_csv, environment_snapshot, latency_summary, model_size_mb, now_id, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX Runtime CPUExecutionProvider benchmark")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--csv", default="results/raw_csv/ort_benchmark.csv")
    parser.add_argument("--json", default="results/json/ort_benchmark.json")
    parser.add_argument("--optimized-model", default="")
    parser.add_argument("--precision", default="fp32")
    return parser.parse_args()


def main() -> None:
    import numpy as np
    import onnxruntime as ort
    import psutil

    args = parse_args()
    run_id = now_id()
    model_path = Path(args.model)
    image = load_image(args.source, args.imgsz)
    tensor = nchw_float32_bgr(image)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if args.optimized_model:
        Path(args.optimized_model).parent.mkdir(parents=True, exist_ok=True)
        so.optimized_model_filepath = args.optimized_model

    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]

    for _ in range(args.warmup):
        sess.run(output_names, {input_name: tensor})

    proc = psutil.Process()
    peak_mem = proc.memory_info().rss / (1024 * 1024)
    values: List[float] = []
    rows: List[Dict[str, Any]] = []
    last_shapes: List[List[int]] = []

    for i in range(args.runs):
        t0 = time.perf_counter()
        outputs = sess.run(output_names, {input_name: tensor})
        total_ms = (time.perf_counter() - t0) * 1000.0
        values.append(total_ms)
        peak_mem = max(peak_mem, proc.memory_info().rss / (1024 * 1024))
        last_shapes = [list(np.asarray(o).shape) for o in outputs]
        rows.append(
            {
                "run_id": run_id,
                "timestamp": time.strftime("%F %T"),
                "model": str(model_path),
                "engine": "onnxruntime_cpu",
                "precision": args.precision,
                "input_size": args.imgsz,
                "source": args.source,
                "threads": args.threads,
                "affinity": "",
                "warmup": args.warmup,
                "iterations": args.runs,
                "decode_ms": 0.0,
                "preprocess_ms": 0.0,
                "inference_ms": total_ms,
                "postprocess_ms": 0.0,
                "draw_ms": 0.0,
                "total_ms": total_ms,
                "fps": 1000.0 / total_ms if total_ms > 0 else 0.0,
                "model_size_mb": model_size_mb(model_path),
                "peak_mem_mb": round(peak_mem, 3),
                "notes": f"raw_ort_iter={i}",
            }
        )

    append_csv(args.csv, rows)
    total = latency_summary(values)
    env = environment_snapshot()
    env.update({"onnxruntime": ort.__version__})
    report = {
        "run_id": run_id,
        "model": str(model_path),
        "source": args.source,
        "engine": "onnxruntime_cpu",
        "precision": args.precision,
        "imgsz": args.imgsz,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "total_ms": total,
        "fps_mean": 1000.0 / total["mean"] if total["mean"] else 0.0,
        "providers": sess.get_providers(),
        "output_shapes": last_shapes,
        "environment": env,
    }
    write_json(args.json, report)
    print(f"providers: {sess.get_providers()}")
    print(f"output shapes: {last_shapes}")
    print(f"wrote csv: {args.csv}")
    print(f"wrote json: {args.json}")
    print(f"mean: {total['mean']:.2f} ms/image, fps: {report['fps_mean']:.2f}")


if __name__ == "__main__":
    main()

