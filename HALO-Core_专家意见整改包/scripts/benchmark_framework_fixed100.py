#!/usr/bin/env python3
"""Fixed-input pure-forward benchmark for PyTorch JIT and ONNX Runtime.

The file intentionally excludes preprocessing, postprocessing and model loading from
the timed region so its boundary matches ncnn_infer_bench.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable


MAGIC = 0x4E54454E


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=("pytorch-jit", "onnxruntime"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-bin", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--validation-samples", type=int, default=3)
    parser.add_argument("--dump-first-output", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--restart", type=int, required=True)
    return parser.parse_args()


def configure_threads(threads: int) -> None:
    value = str(threads)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = value
    os.environ["OMP_DYNAMIC"] = "FALSE"


def read_fixed_inputs(path: Path):
    import numpy as np

    with path.open("rb") as handle:
        header = handle.read(20)
    if len(header) != 20:
        raise ValueError("truncated tensor header")
    magic, count, width, height, channels = struct.unpack("<5I", header)
    if magic != MAGIC:
        raise ValueError(f"bad tensor magic: 0x{magic:08x}")
    expected = 20 + count * width * height * channels * 4
    if path.stat().st_size != expected:
        raise ValueError(f"tensor byte count mismatch: {path.stat().st_size} != {expected}")
    mapped = np.memmap(path, mode="r", dtype="<f4", offset=20, shape=(count, channels, height, width))
    # Match the NCNN runner, which loads all tensors into writable resident RAM
    # before warmup.  The copy is outside every timed region.
    data = np.array(mapped, dtype=np.float32, copy=True, order="C")
    return data, {"count": count, "width": width, "height": height, "channels": channels}


def flatten_primary_output(value: Any):
    if isinstance(value, dict):
        return flatten_primary_output(next(iter(value.values())))
    if isinstance(value, (tuple, list)):
        return flatten_primary_output(value[0])
    return value


def make_pytorch(model_path: Path, threads: int):
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model = torch.jit.load(str(model_path), map_location="cpu").eval()

    def run(array):
        tensor = torch.from_numpy(np.asarray(array))
        with torch.inference_mode():
            return flatten_primary_output(model(tensor))

    def to_numpy(value):
        return flatten_primary_output(value).detach().cpu().contiguous().numpy()

    return run, to_numpy, {"torch": torch.__version__, "mkldnn_enabled": bool(torch.backends.mkldnn.enabled)}


def make_onnxruntime(model_path: Path, threads: int):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [item.name for item in session.get_outputs()]

    def run(array):
        return session.run(output_names, {input_name: np.asarray(array)})

    def to_numpy(value):
        return np.asarray(flatten_primary_output(value))

    return run, to_numpy, {
        "onnxruntime": ort.__version__,
        "providers": session.get_providers(),
        "input_name": input_name,
        "output_names": output_names,
    }


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * q
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return sorted_values[low] * (1.0 - fraction) + sorted_values[high] * fraction


def summarize(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    mean = statistics.fmean(ordered) if ordered else 0.0
    return {
        "n": len(ordered),
        "mean_ms": mean,
        "p50_ms": percentile(ordered, 0.50),
        "p95_ms": percentile(ordered, 0.95),
        "min_ms": ordered[0] if ordered else 0.0,
        "max_ms": ordered[-1] if ordered else 0.0,
        "fps_mean": 1000.0 / mean if mean else 0.0,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_temperature() -> float | None:
    path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return float(path.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def main() -> None:
    args = parse_args()
    configure_threads(args.threads)
    import numpy as np

    model_path = Path(args.model).resolve()
    input_path = Path(args.input_bin).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    inputs, meta = read_fixed_inputs(input_path)

    factory = make_pytorch if args.engine == "pytorch-jit" else make_onnxruntime
    run, to_numpy, engine_meta = factory(model_path, args.threads)
    sample0 = np.ascontiguousarray(inputs[0:1])
    for _ in range(args.warmup):
        run(sample0)

    start_temp = current_temperature()
    usage0 = resource.getrusage(resource.RUSAGE_SELF)
    values: list[float] = []
    gc.collect()
    gc.disable()
    try:
        for _ in range(args.passes):
            for index in range(meta["count"]):
                array = np.ascontiguousarray(inputs[index : index + 1])
                start = time.perf_counter_ns()
                run(array)
                stop = time.perf_counter_ns()
                values.append((stop - start) / 1_000_000.0)
    finally:
        gc.enable()
    usage1 = resource.getrusage(resource.RUSAGE_SELF)
    end_temp = current_temperature()

    validation = []
    first_array = None
    for index in range(min(args.validation_samples, meta["count"])):
        array = np.ascontiguousarray(inputs[index : index + 1])
        result = np.asarray(to_numpy(run(array)), dtype=np.float32)
        if first_array is None:
            first_array = result.copy()
        validation.append(
            {
                "sample": index,
                "shape": list(result.shape),
                "dtype": str(result.dtype),
                "all_finite": bool(np.isfinite(result).all()),
                "min": float(result.min()),
                "max": float(result.max()),
                "mean": float(result.mean()),
                "sha256_le_f32": hashlib.sha256(result.astype("<f4", copy=False).tobytes(order="C")).hexdigest(),
            }
        )
    if args.dump_first_output and first_array is not None:
        dump_path = Path(args.dump_first_output).resolve()
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(dump_path, first_array)

    report = {
        "schema_version": 1,
        "experiment_id": "HC-REVIEW-R1-CROSS-FRAMEWORK",
        "arm": args.arm,
        "restart": args.restart,
        "engine": args.engine,
        "model": {"path": str(model_path), "bytes": model_path.stat().st_size, "sha256": sha256_file(model_path)},
        "input": {"path": str(input_path), "bytes": input_path.stat().st_size, "sha256": sha256_file(input_path), **meta},
        "protocol": {
            "threads": args.threads,
            "warmup": args.warmup,
            "passes": args.passes,
            "timing_boundary": "model_forward_only",
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        },
        "latency": summarize(values),
        "validation": validation,
        "temperature_c": {"start": start_temp, "end": end_temp},
        "resource_delta": {
            "user_s": usage1.ru_utime - usage0.ru_utime,
            "system_s": usage1.ru_stime - usage0.ru_stime,
            "minor_faults": usage1.ru_minflt - usage0.ru_minflt,
            "major_faults": usage1.ru_majflt - usage0.ru_majflt,
            "voluntary_context_switches": usage1.ru_nvcsw - usage0.ru_nvcsw,
            "involuntary_context_switches": usage1.ru_nivcsw - usage0.ru_nivcsw,
            "max_rss_kib": usage1.ru_maxrss,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            **engine_meta,
        },
    }
    if not all(item["all_finite"] for item in validation):
        raise RuntimeError("non-finite output detected")
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm": args.arm, "restart": args.restart, **report["latency"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
