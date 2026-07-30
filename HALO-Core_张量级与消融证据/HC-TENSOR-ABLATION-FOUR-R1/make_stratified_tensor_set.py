#!/usr/bin/env python3
"""Build one immutable, auditable FP32 tensor set from registered videos.

The NTEN payload is deliberately backend-neutral.  Every benchmark consumes
the exact same little-endian, planar RGB/NCHW float32 tensors, so decoding and
preprocessing are outside the timed forward boundary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import pathlib
import platform
import struct
import sys
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np


MAGIC = 0x4E54454E  # "NTEN" as a little-endian uint32.
CHANNELS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a stratified shared tensor corpus")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="LABEL=VIDEO",
        help="Registered source video; repeat once per source in the desired order",
    )
    parser.add_argument("--per-source", type=int, required=True)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--output-bin", required=True)
    parser.add_argument("--manifest", required=True)
    return parser.parse_args()


def sha256_file(path: pathlib.Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sources(values: Iterable[str]) -> List[Tuple[str, pathlib.Path]]:
    parsed: List[Tuple[str, pathlib.Path]] = []
    labels = set()
    for value in values:
        if "=" not in value:
            raise ValueError("--source must use LABEL=VIDEO syntax: %s" % value)
        label, raw_path = value.split("=", 1)
        label = label.strip()
        path = pathlib.Path(raw_path).expanduser().resolve()
        if not label or label in labels:
            raise ValueError("source labels must be non-empty and unique: %s" % label)
        if not path.is_file():
            raise FileNotFoundError(path)
        labels.add(label)
        parsed.append((label, path))
    return parsed


def registered_video(path: pathlib.Path) -> Dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("could not open registered video: %s" % path)
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if frame_count <= 0 or width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("invalid video metadata for %s" % path)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "fps": fps,
    }


def stratified_indices(frame_count: int, sample_count: int) -> List[int]:
    if sample_count <= 0:
        raise ValueError("--per-source must be positive")
    if frame_count < sample_count:
        raise ValueError("video has fewer frames than requested samples")
    indices = [int(math.floor((index + 0.5) * frame_count / sample_count)) for index in range(sample_count)]
    indices = [min(frame_count - 1, max(0, value)) for value in indices]
    if len(set(indices)) != sample_count:
        raise RuntimeError("stratified sampling produced duplicate indices")
    return indices


def letterbox(frame: np.ndarray, size: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    height, width = frame.shape[:2]
    gain = min(size / float(height), size / float(width))
    resized_width = int(round(width * gain))
    resized_height = int(round(height * gain))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - resized_width) / 2.0
    pad_y = (size - resized_height) / 2.0
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas, {
        "gain": gain,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "left": left,
        "top": top,
    }


def to_nchw_rgb(image: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / np.float32(255.0)
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.ascontiguousarray(tensor, dtype="<f4")


def decode_selected(
    label: str,
    metadata: Dict[str, Any],
    indices: List[int],
    input_size: int,
) -> List[Tuple[bytes, Dict[str, Any]]]:
    capture = cv2.VideoCapture(metadata["path"])
    if not capture.isOpened():
        raise RuntimeError("could not reopen registered video: %s" % metadata["path"])
    wanted = set(indices)
    decoded: Dict[int, Tuple[bytes, Dict[str, Any]]] = {}
    frame_index = 0
    maximum = indices[-1]
    while frame_index <= maximum:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame_index in wanted:
            if frame.shape[1] != metadata["width"] or frame.shape[0] != metadata["height"]:
                raise RuntimeError("decoded geometry changed at %s frame %d" % (label, frame_index))
            canvas, geometry = letterbox(frame, input_size)
            tensor = to_nchw_rgb(canvas)
            payload = tensor.tobytes(order="C")
            decoded[frame_index] = (
                payload,
                {
                    "source": label,
                    "frame_index_zero_based": frame_index,
                    "decoded_bgr_sha256": hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest(),
                    "tensor_sha256": hashlib.sha256(payload).hexdigest(),
                    "tensor_min": float(tensor.min()),
                    "tensor_max": float(tensor.max()),
                    "tensor_mean": float(tensor.mean(dtype=np.float64)),
                    "letterbox": geometry,
                },
            )
        frame_index += 1
    capture.release()
    missing = [index for index in indices if index not in decoded]
    if missing:
        raise RuntimeError("failed to decode registered frames from %s: %s" % (label, missing))
    return [decoded[index] for index in indices]


def main() -> None:
    args = parse_args()
    if args.input_size <= 0:
        raise ValueError("--input-size must be positive")
    sources = parse_sources(args.source)
    output_bin = pathlib.Path(args.output_bin).expanduser().resolve()
    manifest_path = pathlib.Path(args.manifest).expanduser().resolve()
    output_bin.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if output_bin.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite an existing tensor corpus or manifest")

    source_records: List[Dict[str, Any]] = []
    samples: List[Tuple[bytes, Dict[str, Any]]] = []
    for label, path in sources:
        metadata = registered_video(path)
        metadata["label"] = label
        indices = stratified_indices(metadata["frame_count"], args.per_source)
        metadata["sampling"] = {
            "method": "uniform_stratified_midpoint",
            "formula": "floor((i + 0.5) * frame_count / per_source)",
            "indices_zero_based": indices,
        }
        source_records.append(metadata)
        samples.extend(decode_selected(label, metadata, indices, args.input_size))

    expected_count = len(sources) * args.per_source
    if len(samples) != expected_count:
        raise RuntimeError("generated %d samples, expected %d" % (len(samples), expected_count))

    header = struct.pack("<IIIII", MAGIC, expected_count, args.input_size, args.input_size, CHANNELS)
    whole_digest = hashlib.sha256()
    whole_digest.update(header)
    with output_bin.open("xb") as handle:
        handle.write(header)
        for payload, _ in samples:
            handle.write(payload)
            whole_digest.update(payload)
        handle.flush()

    expected_size = 20 + expected_count * CHANNELS * args.input_size * args.input_size * 4
    actual_size = output_bin.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError("tensor corpus size mismatch: %d != %d" % (actual_size, expected_size))
    file_sha = sha256_file(output_bin)
    if file_sha != whole_digest.hexdigest():
        raise RuntimeError("streaming and reread SHA-256 values disagree")

    script_path = pathlib.Path(__file__).resolve()
    manifest = {
        "schema_version": 1,
        "experiment_id": "HC-TENSOR-ABLATION-FOUR-R1",
        "created_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
        "purpose": "shared backend-neutral input for the four-route tensor benchmark and HALO ablations",
        "route_scope": [
            "pytorch_original_yolo11n",
            "onnxruntime_original_yolo11n",
            "preliminary_final_ncnn",
            "halo_hc_cv44_final",
        ],
        "explicit_exclusion": "stock NCNN is not a formal route and is absent from all comparisons",
        "binary_format": {
            "name": "NTEN",
            "header": "little-endian uint32 magic,count,width,height,channels",
            "magic_hex": "0x4E54454E",
            "payload": "count contiguous tensors, each little-endian float32 planar RGB [C,H,W]",
            "header_bytes": 20,
        },
        "preprocessing": {
            "input_size": args.input_size,
            "resize": "OpenCV INTER_LINEAR",
            "gain": "min(input_size/source_height, input_size/source_width)",
            "canvas": "uint8 BGR filled with 114",
            "placement": "centered; left/top=int(round(pad-0.1))",
            "color": "BGR to RGB",
            "normalization": "float32 / 255.0",
            "layout": "planar contiguous CHW; batch dimension added by each backend runner",
        },
        "count": expected_count,
        "per_source": args.per_source,
        "shape_per_tensor": [CHANNELS, args.input_size, args.input_size],
        "dtype": "little-endian float32",
        "tensor_file": {
            "path": str(output_bin),
            "bytes": actual_size,
            "sha256": file_sha,
        },
        "sources": source_records,
        "samples": [record for _, record in samples],
        "generator": {
            "path": str(script_path),
            "sha256": sha256_file(script_path),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": int(cv2.getNumThreads()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"count": expected_count, "bytes": actual_size, "sha256": file_sha, "manifest": str(manifest_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
