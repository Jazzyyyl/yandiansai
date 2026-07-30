#!/usr/bin/env python3
"""Inspect the registered binary stream emitted by ncnn_batch_output_stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
from typing import Any, Dict, List

import numpy as np


STREAM_MAGIC = 0x48433234


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_exact(handle: Any, size: int) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise RuntimeError("truncated NCNN output stream")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--first-output-npy")
    args = parser.parse_args()
    stream_path = pathlib.Path(args.stream).resolve()
    output_path = pathlib.Path(args.output_json).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    first_path = pathlib.Path(args.first_output_npy).resolve() if args.first_output_npy else None
    if first_path is not None and first_path.exists():
        raise FileExistsError(first_path)

    samples: List[Dict[str, Any]] = []
    first_array = None
    with stream_path.open("rb") as handle:
        magic, count = struct.unpack("<II", read_exact(handle, 8))
        if magic != STREAM_MAGIC:
            raise RuntimeError("invalid NCNN stream magic: 0x%08X" % magic)
        for ordinal in range(count):
            index, dims, width, height, depth, channels, elempack = struct.unpack(
                "<Iiiiiii", read_exact(handle, 28)
            )
            byte_count = struct.unpack("<Q", read_exact(handle, 8))[0]
            payload = read_exact(handle, byte_count)
            if index != ordinal or dims < 1 or dims > 4 or min(width, height, depth, channels, elempack) <= 0:
                raise RuntimeError("invalid NCNN stream metadata at sample %d" % ordinal)
            scalar_count = width * height * depth * channels * elempack
            if byte_count not in (scalar_count * 2, scalar_count * 4):
                raise RuntimeError("unsupported NCNN element size at sample %d" % ordinal)
            dtype = np.dtype("<f4" if byte_count == scalar_count * 4 else "<f2")
            array = np.frombuffer(payload, dtype=dtype).copy()
            if first_array is None:
                # NCNN stores an unpacked 2-D detector output as [h, w].
                if dims == 1:
                    first_array = array.reshape(width)
                elif dims == 2:
                    first_array = array.reshape(height, width)
                elif dims == 3:
                    first_array = array.reshape(channels, height, width)
                else:
                    first_array = array.reshape(channels, depth, height, width)
            samples.append(
                {
                    "index": index,
                    "dims": dims,
                    "w": width,
                    "h": height,
                    "d": depth,
                    "c": channels,
                    "elempack": elempack,
                    "bytes": byte_count,
                    "dtype": str(dtype),
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    "minimum": float(array.min()),
                    "maximum": float(array.max()),
                    "mean": float(array.mean(dtype=np.float64)),
                    "nonfinite_count": int(array.size - np.count_nonzero(np.isfinite(array))),
                }
            )
        if handle.read(1):
            raise RuntimeError("unexpected trailing bytes in NCNN stream")

    assert first_array is not None
    if first_path is not None:
        first_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(first_path, first_array, allow_pickle=False)
    report = {
        "schema_version": 1,
        "stream": {
            "path": str(stream_path),
            "bytes": stream_path.stat().st_size,
            "sha256": sha256_file(stream_path),
            "sample_count": len(samples),
        },
        "first_output_npy": str(first_path) if first_path is not None else None,
        "first_output_shape": list(first_array.shape),
        "samples": samples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(samples), "shape": list(first_array.shape), "sha256": report["stream"]["sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
