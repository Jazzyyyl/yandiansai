#!/usr/bin/env python3
"""Compare two first-sample backend arrays without changing either artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from typing import Any, Dict

import numpy as np


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: pathlib.Path, array: np.ndarray) -> Dict[str, Any]:
    return {
        "path": str(path),
        "file_sha256": sha256_file(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "elements": int(array.size),
        "finite": bool(np.isfinite(array).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--atol", type=float, default=1.0e-3)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    args = parser.parse_args()

    reference_path = pathlib.Path(args.reference).resolve()
    candidate_path = pathlib.Path(args.candidate).resolve()
    output_path = pathlib.Path(args.output_json).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    reference = np.load(reference_path, allow_pickle=False)
    candidate = np.load(candidate_path, allow_pickle=False)
    normalization = "none"
    if reference.shape != candidate.shape:
        if reference.ndim == candidate.ndim + 1 and reference.shape[0] == 1 and reference.shape[1:] == candidate.shape:
            reference = reference[0]
            normalization = "removed_reference_leading_batch_dimension_of_one"
        elif candidate.ndim == reference.ndim + 1 and candidate.shape[0] == 1 and candidate.shape[1:] == reference.shape:
            candidate = candidate[0]
            normalization = "removed_candidate_leading_batch_dimension_of_one"
        else:
            raise RuntimeError("shape mismatch: %s != %s" % (reference.shape, candidate.shape))
    reference64 = reference.astype(np.float64, copy=False).reshape(-1)
    candidate64 = candidate.astype(np.float64, copy=False).reshape(-1)
    if not np.isfinite(reference64).all() or not np.isfinite(candidate64).all():
        raise RuntimeError("non-finite array")
    difference = candidate64 - reference64
    denominator = np.linalg.norm(reference64) * np.linalg.norm(candidate64)
    cosine = float(np.dot(reference64, candidate64) / denominator) if denominator else 1.0
    report = {
        "schema_version": 1,
        "reference": describe(reference_path, reference),
        "candidate": describe(candidate_path, candidate),
        "shape_normalization": normalization,
        "tolerances": {"atol": args.atol, "rtol": args.rtol},
        "metrics": {
            "max_abs": float(np.max(np.abs(difference))),
            "mean_abs": float(np.mean(np.abs(difference))),
            "rmse": float(np.sqrt(np.mean(np.square(difference)))),
            "cosine_similarity": cosine,
            "allclose": bool(np.allclose(reference64, candidate64, atol=args.atol, rtol=args.rtol)),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
