#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def latency(report: dict) -> tuple[float, float, int]:
    if "latency" in report:
        node = report["latency"]
        return float(node["mean_ms"]), float(node["p50_ms"]), int(node["n"])
    return float(report["mean_ms"]), float(report["p50_ms"]), int(report["input_samples"]) * int(report["runs"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--temperature-delta", type=float, required=True)
    args = parser.parse_args()
    directory = Path(args.dir)
    errors: list[str] = []
    if args.temperature_delta > 5.0:
        errors.append(f"temperature_delta={args.temperature_delta:.3f}>5")
    for arm in args.arms:
        path = directory / f"{arm}.json"
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            mean, p50, count = latency(report)
            if count != 100:
                errors.append(f"{arm}:measurements={count}")
            if p50 <= 0 or mean / p50 > 1.10:
                errors.append(f"{arm}:mean_p50_ratio={mean / p50 if p50 else 999:.6f}")
            if "validation" in report and not all(row.get("all_finite", False) for row in report["validation"]):
                errors.append(f"{arm}:non_finite")
        except Exception as exc:  # Keep the entire block and the precise failure.
            errors.append(f"{arm}:{type(exc).__name__}:{exc}")
    result = {"status": "VALID" if not errors else "INVALID", "errors": errors}
    (directory / "block_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["status"])
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()

