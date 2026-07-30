#!/usr/bin/env python3
"""Benchmark raw PyTorch or ONNX Runtime forward calls on an NTEN corpus."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import struct
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


MAGIC = 0x4E54454E


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raw tensor forward benchmark")
    parser.add_argument("--engine", choices=("pytorch", "ort"), required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-bin", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--first-output-npy")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--interop-threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--passes", type=int, default=1)
    return parser.parse_args()


def sha256_file(path: pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_nten(path: pathlib.Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(20)
    if len(header) != 20:
        raise RuntimeError("truncated NTEN header")
    magic, count, width, height, channels = struct.unpack("<IIIII", header)
    if magic != MAGIC:
        raise RuntimeError("invalid NTEN magic: 0x%08X" % magic)
    if count <= 0 or width <= 0 or height <= 0 or channels <= 0:
        raise RuntimeError("invalid NTEN dimensions")
    expected_size = 20 + count * channels * height * width * 4
    if file_size != expected_size:
        raise RuntimeError("NTEN size mismatch: %d != %d" % (file_size, expected_size))
    flat = np.memmap(path, mode="r", dtype="<f4", offset=20, shape=(count, channels, height, width))
    tensors = np.asarray(flat).copy(order="C")
    if not np.isfinite(tensors).all():
        raise RuntimeError("NTEN input contains NaN or Inf")
    return tensors, {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": file_size,
        "count": count,
        "shape_per_tensor": [channels, height, width],
        "dtype": str(tensors.dtype),
        "minimum": float(tensors.min()),
        "maximum": float(tensors.max()),
        "mean": float(tensors.mean(dtype=np.float64)),
    }


def first_array(value: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return np.ascontiguousarray(value.detach().cpu().numpy())
    except ImportError:
        pass
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if isinstance(value, dict):
        for key in sorted(value):
            try:
                return first_array(value[key])
            except (TypeError, ValueError):
                continue
    if isinstance(value, (tuple, list)):
        for item in value:
            try:
                return first_array(item)
            except (TypeError, ValueError):
                continue
    raise TypeError("backend output contains no tensor/ndarray")


def latency_summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError("latency list is empty or non-finite")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "count": int(array.size),
        "mean_ms": mean,
        "p50_ms": float(np.percentile(array, 50.0)),
        "p95_ms": float(np.percentile(array, 95.0)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
        "std_ms": std,
        "cv_percent": 100.0 * std / mean if mean > 0 else float("inf"),
        "fps_from_mean": 1000.0 / mean if mean > 0 else 0.0,
    }


def output_summary(array: np.ndarray) -> Dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    finite = np.isfinite(contiguous)
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "bytes": int(contiguous.nbytes),
        "sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
        "finite_count": int(np.count_nonzero(finite)),
        "nonfinite_count": int(contiguous.size - np.count_nonzero(finite)),
        "minimum": float(contiguous[finite].min()) if finite.any() else None,
        "maximum": float(contiguous[finite].max()) if finite.any() else None,
        "mean": float(contiguous[finite].mean(dtype=np.float64)) if finite.any() else None,
        "std": float(contiguous[finite].std(dtype=np.float64)) if finite.any() else None,
    }


def main() -> None:
    args = parse_args()
    if args.threads <= 0 or args.interop_threads <= 0 or args.warmup < 0 or args.passes <= 0:
        raise ValueError("thread counts and passes must be positive; warmup must be non-negative")
    process_start = time.perf_counter()
    model_path = pathlib.Path(args.model).expanduser().resolve()
    input_path = pathlib.Path(args.input_bin).expanduser().resolve()
    output_path = pathlib.Path(args.output_json).expanduser().resolve()
    if not model_path.is_file() or not input_path.is_file():
        raise FileNotFoundError("model and input corpus must exist")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError("refusing to overwrite formal benchmark output: %s" % output_path)
    if args.first_output_npy:
        first_output_path: Optional[pathlib.Path] = pathlib.Path(args.first_output_npy).expanduser().resolve()
        first_output_path.parent.mkdir(parents=True, exist_ok=True)
        if first_output_path.exists():
            raise FileExistsError("refusing to overwrite first output: %s" % first_output_path)
    else:
        first_output_path = None

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    tensors, input_record = load_nten(input_path)
    load_complete_ms = (time.perf_counter() - process_start) * 1000.0

    environment: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "logical_cpu_count": os.cpu_count(),
        "environment_threads": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
    }
    forward = None
    inference_context = contextlib.nullcontext

    if args.engine == "pytorch":
        import torch
        import ultralytics
        from ultralytics import YOLO

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.interop_threads)
        torch.set_grad_enabled(False)
        wrapper = YOLO(str(model_path))
        model = wrapper.model.to("cpu").float().eval()
        # Ultralytics' normal predict path builds a fused inference model.  Do
        # the same explicitly here so the raw-tensor boundary preserves the
        # already registered PyTorch route instead of timing an unfused
        # training graph.
        if hasattr(model, "fuse"):
            model.fuse()
        fused_state = bool(model.is_fused()) if hasattr(model, "is_fused") else None

        def forward(index: int) -> Any:
            return model(torch.from_numpy(tensors[index : index + 1]))

        inference_context = torch.inference_mode
        environment.update(
            {
                "torch": torch.__version__,
                "ultralytics": ultralytics.__version__,
                "torch_threads": int(torch.get_num_threads()),
                "torch_interop_threads": int(torch.get_num_interop_threads()),
                "model_call": "YOLO(checkpoint).model.eval().fuse()(torch.from_numpy(shared_tensor[None]))",
                "ultralytics_default_inference_fusion_applied": True,
                "model_reports_fused": fused_state,
                "device": "cpu",
                "dtype": "float32",
            }
        )
    else:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        output_names = [output.name for output in session.get_outputs()]

        def forward(index: int) -> Any:
            return session.run(output_names, {input_name: tensors[index : index + 1]})

        environment.update(
            {
                "onnxruntime": ort.__version__,
                "providers": session.get_providers(),
                "intra_op_num_threads": args.threads,
                "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL",
                "graph_optimization": "ORT_ENABLE_ALL",
                "input_name": input_name,
                "output_names": output_names,
                "model_call": "InferenceSession.run(outputs, {input_name: shared_tensor[None]})",
            }
        )

    assert forward is not None
    first_result: Any = None
    with inference_context():
        for warmup_index in range(args.warmup):
            forward(warmup_index % tensors.shape[0])
        latencies_ms: List[float] = []
        for _ in range(args.passes):
            for tensor_index in range(tensors.shape[0]):
                start_ns = time.perf_counter_ns()
                result = forward(tensor_index)
                elapsed_ns = time.perf_counter_ns() - start_ns
                latencies_ms.append(elapsed_ns / 1_000_000.0)
                if first_result is None:
                    first_result = result

    first_output = first_array(first_result)
    if not np.isfinite(first_output).all():
        raise RuntimeError("first backend output contains NaN or Inf")
    if first_output_path is not None:
        np.save(first_output_path, first_output, allow_pickle=False)
    process_wall_ms = (time.perf_counter() - process_start) * 1000.0
    report = {
        "schema_version": 1,
        "experiment_id": "HC-TENSOR-ABLATION-FOUR-R1",
        "created_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
        "route": args.route,
        "engine": args.engine,
        "boundary": "one raw backend forward call on one prebuilt [1,3,640,640] FP32 tensor",
        "excluded_from_timing": "video decode, letterbox, color conversion, normalization, model/session load, warmup, output inspection",
        "model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "bytes": model_path.stat().st_size,
        },
        "input": input_record,
        "threads": args.threads,
        "interop_threads_argument": args.interop_threads,
        "warmup": args.warmup,
        "passes": args.passes,
        "timing": latency_summary(latencies_ms),
        "first_output": output_summary(first_output),
        "first_output_npy": str(first_output_path) if first_output_path is not None else None,
        "input_load_complete_ms": load_complete_ms,
        "process_wall_ms_including_load_warmup_and_inspection": process_wall_ms,
        "environment": environment,
    }
    if not math.isfinite(report["timing"]["mean_ms"]):
        raise RuntimeError("non-finite timing result")
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"route": args.route, "mean_ms": report["timing"]["mean_ms"], "p95_ms": report["timing"]["p95_ms"], "cv_percent": report["timing"]["cv_percent"]}, sort_keys=True))


if __name__ == "__main__":
    main()
