#!/usr/bin/env python3
"""Full-corpus PyTorch/ONNX Runtime output-equivalence audit on NTEN inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import struct
import sys
from typing import Any, Dict, List, Tuple

import numpy as np


MAGIC = 0x4E54454E


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_nten(path: pathlib.Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with path.open("rb") as handle:
        header = handle.read(20)
    if len(header) != 20:
        raise RuntimeError("truncated NTEN header")
    magic, count, width, height, channels = struct.unpack("<IIIII", header)
    if magic != MAGIC or count <= 0 or channels != 3:
        raise RuntimeError("invalid NTEN header")
    expected = 20 + count * channels * height * width * 4
    if path.stat().st_size != expected:
        raise RuntimeError("invalid NTEN size")
    mapped = np.memmap(path, mode="r", dtype="<f4", offset=20, shape=(count, channels, height, width))
    tensors = np.asarray(mapped).copy(order="C")
    if not np.isfinite(tensors).all():
        raise RuntimeError("non-finite NTEN input")
    return tensors, {"path": str(path), "sha256": sha256_file(path), "count": count, "shape": [channels, height, width]}


def first_array(value: Any) -> np.ndarray:
    import torch

    if isinstance(value, torch.Tensor):
        return np.ascontiguousarray(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if isinstance(value, dict):
        for key in sorted(value):
            try:
                return first_array(value[key])
            except TypeError:
                pass
    if isinstance(value, (tuple, list)):
        for item in value:
            try:
                return first_array(item)
            except TypeError:
                pass
    raise TypeError("no tensor-like backend output")


def normalize_shapes(reference: np.ndarray, candidate: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    if reference.shape == candidate.shape:
        return reference, candidate, "none"
    if reference.ndim == candidate.ndim + 1 and reference.shape[0] == 1 and reference.shape[1:] == candidate.shape:
        return reference[0], candidate, "removed_reference_leading_batch_dimension_of_one"
    if candidate.ndim == reference.ndim + 1 and candidate.shape[0] == 1 and candidate.shape[1:] == reference.shape:
        return reference, candidate[0], "removed_candidate_leading_batch_dimension_of_one"
    raise RuntimeError("backend output shape mismatch: %s vs %s" % (reference.shape, candidate.shape))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytorch-model", required=True)
    parser.add_argument("--ort-model", required=True)
    parser.add_argument("--input-bin", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--interop-threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--atol", type=float, default=0.01)
    parser.add_argument("--rtol", type=float, default=0.001)
    args = parser.parse_args()
    if args.threads <= 0 or args.interop_threads <= 0 or args.warmup < 0:
        raise ValueError("invalid thread/warmup configuration")

    pytorch_path = pathlib.Path(args.pytorch_model).resolve()
    ort_path = pathlib.Path(args.ort_model).resolve()
    input_path = pathlib.Path(args.input_bin).resolve()
    output_path = pathlib.Path(args.output_json).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    tensors, input_record = load_nten(input_path)

    import onnxruntime as ort
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_grad_enabled(False)
    pytorch_model = YOLO(str(pytorch_path)).model.to("cpu").float().eval()
    if hasattr(pytorch_model, "fuse"):
        pytorch_model.fuse()

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(ort_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]

    with torch.inference_mode():
        for index in range(args.warmup):
            tensor = tensors[index % tensors.shape[0] : index % tensors.shape[0] + 1]
            pytorch_model(torch.from_numpy(tensor))
            session.run(output_names, {input_name: tensor})

        samples: List[Dict[str, Any]] = []
        total_elements = 0
        sum_abs = 0.0
        sum_square = 0.0
        maximum_abs = 0.0
        dot = 0.0
        reference_norm_square = 0.0
        candidate_norm_square = 0.0
        allclose_samples = 0
        reference_stream = hashlib.sha256()
        candidate_stream = hashlib.sha256()
        shape_normalization = "none"
        for index in range(tensors.shape[0]):
            tensor = tensors[index : index + 1]
            reference = first_array(pytorch_model(torch.from_numpy(tensor)))
            candidate = first_array(session.run(output_names, {input_name: tensor}))
            reference, candidate, normalization = normalize_shapes(reference, candidate)
            if index == 0:
                shape_normalization = normalization
            elif normalization != shape_normalization:
                raise RuntimeError("inconsistent shape normalization across samples")
            if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
                raise RuntimeError("non-finite backend output")
            reference_c = np.ascontiguousarray(reference)
            candidate_c = np.ascontiguousarray(candidate)
            reference_stream.update(reference_c.tobytes(order="C"))
            candidate_stream.update(candidate_c.tobytes(order="C"))
            reference64 = reference_c.astype(np.float64, copy=False).reshape(-1)
            candidate64 = candidate_c.astype(np.float64, copy=False).reshape(-1)
            difference = candidate64 - reference64
            absolute = np.abs(difference)
            sample_dot = float(np.dot(reference64, candidate64))
            sample_ref_norm = float(np.dot(reference64, reference64))
            sample_cand_norm = float(np.dot(candidate64, candidate64))
            sample_denominator = np.sqrt(sample_ref_norm * sample_cand_norm)
            sample_allclose = bool(np.allclose(reference64, candidate64, atol=args.atol, rtol=args.rtol))
            allclose_samples += int(sample_allclose)
            sample = {
                "index": index,
                "shape": list(reference_c.shape),
                "reference_sha256": hashlib.sha256(reference_c.tobytes(order="C")).hexdigest(),
                "candidate_sha256": hashlib.sha256(candidate_c.tobytes(order="C")).hexdigest(),
                "max_abs": float(absolute.max()),
                "mean_abs": float(absolute.mean(dtype=np.float64)),
                "rmse": float(np.sqrt(np.mean(np.square(difference), dtype=np.float64))),
                "cosine_similarity": sample_dot / sample_denominator if sample_denominator else 1.0,
                "allclose": sample_allclose,
            }
            samples.append(sample)
            total_elements += reference64.size
            sum_abs += float(absolute.sum(dtype=np.float64))
            sum_square += float(np.square(difference).sum(dtype=np.float64))
            maximum_abs = max(maximum_abs, sample["max_abs"])
            dot += sample_dot
            reference_norm_square += sample_ref_norm
            candidate_norm_square += sample_cand_norm

    denominator = np.sqrt(reference_norm_square * candidate_norm_square)
    report = {
        "schema_version": 1,
        "experiment_id": "HC-TENSOR-ABLATION-FOUR-R1",
        "scope": "all shared tensors; first registered raw detector output",
        "input": input_record,
        "pytorch_model": {"path": str(pytorch_path), "sha256": sha256_file(pytorch_path)},
        "ort_model": {"path": str(ort_path), "sha256": sha256_file(ort_path)},
        "threads": {"pytorch_intra": args.threads, "pytorch_interop": args.interop_threads, "ort_intra": args.threads, "ort_inter": 1},
        "warmup": args.warmup,
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "shape_normalization": shape_normalization,
        "reference_output_stream_sha256": reference_stream.hexdigest(),
        "candidate_output_stream_sha256": candidate_stream.hexdigest(),
        "aggregate": {
            "sample_count": len(samples),
            "element_count": total_elements,
            "max_abs": maximum_abs,
            "mean_abs": sum_abs / total_elements,
            "rmse": np.sqrt(sum_square / total_elements),
            "cosine_similarity": dot / denominator if denominator else 1.0,
            "allclose_samples": allclose_samples,
            "allclose_fraction": allclose_samples / len(samples),
        },
        "samples": samples,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
