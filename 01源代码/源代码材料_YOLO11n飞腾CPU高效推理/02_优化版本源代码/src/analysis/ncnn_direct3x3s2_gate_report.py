#!/usr/bin/env python3
"""Summarize the NCNN direct 3x3/s2 exact-shape source integration gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_float_bin(path: Path) -> list[float]:
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise ValueError(f"float bin byte size is not divisible by 4: {path}")
    return list(struct.unpack("<" + "f" * (len(data) // 4), data))


def compare_bins(a_path: Path, b_path: Path) -> dict[str, float | int]:
    a = read_float_bin(a_path)
    b = read_float_bin(b_path)
    if len(a) != len(b):
        return {"count": min(len(a), len(b)), "max_abs": float("inf"), "mean_abs": float("inf"), "cosine": 0.0}
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        max_abs = max(max_abs, d)
        sum_abs += d
        dot += x * y
        na += x * x
        nb += y * y
    cosine = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    return {"count": len(a), "max_abs": max_abs, "mean_abs": sum_abs / len(a) if a else 0.0, "cosine": cosine}


def classify(speedup: float, diff: dict[str, Any], gate_speedup: float, gate_mean_abs: float, gate_max_abs: float, gate_cosine: float) -> str:
    if fnum(diff.get("mean_abs"), float("inf")) > gate_mean_abs:
        return "reject_output_mean_abs"
    if fnum(diff.get("max_abs"), float("inf")) > gate_max_abs:
        return "reject_output_max_abs"
    if fnum(diff.get("cosine")) < gate_cosine:
        return "reject_output_cosine"
    if speedup >= gate_speedup:
        return "promote_to_video_coco_gate"
    if speedup >= 1.0:
        return "positive_below_gate_hold"
    return "reject_e2e_regression"


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "baseline_mean_ms",
        "candidate_mean_ms",
        "speedup",
        "baseline_p50_ms",
        "candidate_p50_ms",
        "baseline_p95_ms",
        "candidate_p95_ms",
        "diff_mean_abs",
        "diff_max_abs",
        "diff_cosine",
        "threads",
        "runs",
        "input_samples",
        "decision",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({k: row.get(k) for k in fields})


def write_md(path: Path, report: dict[str, Any]) -> None:
    row = report["row"]
    lines = [
        "# NCNN Direct 3x3 Stride-2 Exact-Shape Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`",
        f"- Speed gate: `{report['gates']['speedup']:.4f}x`; measured `{row['speedup']:.4f}x`",
        f"- Output diff: mean_abs `{row['diff_mean_abs']:.8f}`, max_abs `{row['diff_max_abs']:.8f}`, cosine `{row['diff_cosine']:.8f}`",
        "",
        "## Tensor E2E",
        "",
        "| Metric | Baseline | Candidate |",
        "|---|---:|---:|",
        f"| mean ms | {row['baseline_mean_ms']:.4f} | {row['candidate_mean_ms']:.4f} |",
        f"| p50 ms | {row['baseline_p50_ms']:.4f} | {row['candidate_p50_ms']:.4f} |",
        f"| p95 ms | {row['baseline_p95_ms']:.4f} | {row['candidate_p95_ms']:.4f} |",
        "",
        "## Interpretation",
        "",
        "- This gate integrates exact-shape `3x3/s2` direct convolution kernels into an isolated NCNN source tree.",
        "- The patch is intentionally limited to `642x642 3->16 pack1to8` and `322x322 16->32 pack8`; all other convolution layers keep NCNN's native path.",
        "- AOR is not involved because this is a convolution-kernel source patch, not a math-library fast path.",
        "- If tensor output drift is acceptable and tensor E2E clears the speed gate, the next checks are video E2E and COCO subset accuracy.",
        "",
        "## Artifacts",
        "",
        f"- Baseline JSON: `{report['artifact_paths']['baseline_json']}`",
        f"- Candidate JSON: `{report['artifact_paths']['candidate_json']}`",
        f"- Summary JSON: `{report['artifact_paths']['json']}`",
        f"- CSV: `{report['artifact_paths']['csv']}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-json", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--baseline-bin", required=True)
    parser.add_argument("--candidate-bin", required=True)
    parser.add_argument("--out-json", default="results/json/ncnn_direct3x3s2_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_direct3x3s2_gate.csv")
    parser.add_argument("--md", default="docs/report/ncnn_direct3x3s2_gate.md")
    parser.add_argument("--gate-speedup", type=float, default=1.02)
    parser.add_argument("--gate-mean-abs", type=float, default=3e-3)
    parser.add_argument("--gate-max-abs", type=float, default=5e-2)
    parser.add_argument("--gate-cosine", type=float, default=0.9999)
    args = parser.parse_args()

    baseline = load_json(Path(args.baseline_json))
    candidate = load_json(Path(args.candidate_json))
    diff = compare_bins(Path(args.baseline_bin), Path(args.candidate_bin))
    baseline_ms = fnum(baseline.get("mean_ms"))
    candidate_ms = fnum(candidate.get("mean_ms"))
    speedup = baseline_ms / candidate_ms if baseline_ms > 0 and candidate_ms > 0 else 0.0
    row = {
        "baseline_mean_ms": baseline_ms,
        "candidate_mean_ms": candidate_ms,
        "speedup": speedup,
        "baseline_p50_ms": fnum(baseline.get("p50_ms")),
        "candidate_p50_ms": fnum(candidate.get("p50_ms")),
        "baseline_p95_ms": fnum(baseline.get("p95_ms")),
        "candidate_p95_ms": fnum(candidate.get("p95_ms")),
        "diff_mean_abs": fnum(diff.get("mean_abs")),
        "diff_max_abs": fnum(diff.get("max_abs")),
        "diff_cosine": fnum(diff.get("cosine")),
        "threads": candidate.get("threads", baseline.get("threads")),
        "runs": candidate.get("runs", baseline.get("runs")),
        "input_samples": candidate.get("input_samples", baseline.get("input_samples")),
    }
    decision = classify(speedup, diff, args.gate_speedup, args.gate_mean_abs, args.gate_max_abs, args.gate_cosine)
    row["decision"] = decision
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "gates": {
            "speedup": args.gate_speedup,
            "mean_abs": args.gate_mean_abs,
            "max_abs": args.gate_max_abs,
            "cosine": args.gate_cosine,
        },
        "row": row,
        "output_diff": diff,
        "baseline": baseline,
        "candidate": candidate,
        "artifact_paths": {
            "baseline_json": args.baseline_json,
            "candidate_json": args.candidate_json,
            "baseline_bin": args.baseline_bin,
            "candidate_bin": args.candidate_bin,
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)
    write_md(Path(args.md), report)
    print(f"decision={decision}")
    print(f"speedup={speedup:.4f}")
    print(f"mean_abs={row['diff_mean_abs']:.8f} max_abs={row['diff_max_abs']:.8f} cosine={row['diff_cosine']:.8f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

