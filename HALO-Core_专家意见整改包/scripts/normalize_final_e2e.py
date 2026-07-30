#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("original", "halo"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    if args.kind == "original":
        node = raw["timing"]["total"]
        samples = int(raw["measurements"])
        correctness = True
    else:
        if raw.get("status") != "PASS" or raw.get("selected_stage") != "HC-D4":
            raise ValueError("HALO runner did not retain PASS/HC-D4")
        for stage in ("HC-D1", "HC-D2", "HC-D3", "HC-D4"):
            if not raw["stages"][stage]["correctness_vs_D1"]["passed"]:
                raise ValueError(f"{stage} correctness failed")
        node = raw["stages"]["HC-D4"]["model_tail"]
        samples = int(node["samples"])
        correctness = True
    values = {
        "mean_ms": float(node["mean_ms"]),
        "p50_ms": float(node.get("p50_ms", node.get("median_ms"))),
        "p95_ms": float(node["p95_ms"]),
        "min_ms": float(node["min_ms"]),
        "max_ms": float(node["max_ms"]),
    }
    finite = all(math.isfinite(value) and value > 0 for value in values.values())
    report = {
        "kind": args.kind,
        "input_samples": samples,
        "runs": 1,
        **values,
        "validation": [{"all_finite": finite and correctness}],
        "raw_report": str(args.input),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

