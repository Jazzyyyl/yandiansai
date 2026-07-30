from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(predictions: list[dict[str, Any]], allowed: set[int]) -> dict[tuple[int, int], list[dict[str, Any]]]:
    result: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in predictions:
        image_id = int(item["image_id"])
        if image_id in allowed:
            result[(image_id, int(item["category_id"]))].append(item)
    for values in result.values():
        values.sort(key=lambda item: (-float(item["score"]), tuple(float(x) for x in item["bbox"])))
    return dict(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--score-atol", type=float, default=1e-5)
    parser.add_argument("--bbox-atol", type=float, default=1e-3)
    args = parser.parse_args()

    candidate_path = Path(args.candidate).resolve()
    reference_path = Path(args.reference).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    allowed = {int(row["image_id"]) for row in meta["rows"][: args.limit]}
    if len(allowed) != args.limit:
        raise ValueError("smoke image IDs are not unique")
    candidate = grouped(load(candidate_path), allowed)
    reference = grouped(load(reference_path), allowed)
    keys = sorted(set(candidate) | set(reference))
    count_mismatches = []
    max_score_abs = 0.0
    max_bbox_abs = 0.0
    compared = 0
    finite = True
    for key in keys:
        left = candidate.get(key, [])
        right = reference.get(key, [])
        if len(left) != len(right):
            count_mismatches.append({"key": list(key), "candidate": len(left), "reference": len(right)})
            continue
        for a, b in zip(left, right):
            score_delta = abs(float(a["score"]) - float(b["score"]))
            bbox_delta = max(abs(float(x) - float(y)) for x, y in zip(a["bbox"], b["bbox"]))
            finite = finite and math.isfinite(score_delta) and math.isfinite(bbox_delta)
            max_score_abs = max(max_score_abs, score_delta)
            max_bbox_abs = max(max_bbox_abs, bbox_delta)
            compared += 1
    candidate_count = sum(map(len, candidate.values()))
    reference_count = sum(map(len, reference.values()))
    passed = (
        finite
        and not count_mismatches
        and candidate_count == reference_count
        and max_score_abs <= args.score_atol
        and max_bbox_abs <= args.bbox_atol
    )
    report = {
        "schema_version": 1,
        "experiment_id": "HC-COCO-VAL2017-FOUR-R1",
        "scope": f"first {args.limit} frozen COCO val2017 images",
        "status": "PASS" if passed else "FAIL",
        "candidate": {"path": str(candidate_path), "sha256": sha256(candidate_path), "predictions": candidate_count},
        "reference": {"path": str(reference_path), "sha256": sha256(reference_path), "predictions": reference_count},
        "compared_predictions": compared,
        "count_mismatches": count_mismatches[:50],
        "max_score_abs": max_score_abs,
        "max_bbox_abs": max_bbox_abs,
        "score_atol": args.score_atol,
        "bbox_atol": args.bbox_atol,
        "finite": finite,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
