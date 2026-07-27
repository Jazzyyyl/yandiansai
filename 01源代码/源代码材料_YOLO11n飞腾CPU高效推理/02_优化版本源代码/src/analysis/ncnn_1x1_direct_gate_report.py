#!/usr/bin/env python3
"""Compare baseline NCNN runner with a conditional 1x1 direct-routing candidate."""

from __future__ import annotations

import argparse
import csv
import json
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


def decision(speedup: float, gate: float, baseline_ms: float, candidate_ms: float) -> str:
    if baseline_ms <= 0 or candidate_ms <= 0:
        return "invalid_measurement"
    if speedup >= gate:
        return "promote_to_video_e2e_and_source_profile"
    if speedup >= 1.0:
        return "positive_below_gate_hold_for_real_direct_kernel"
    return "reject_generic_direct_routing_candidate"


def write_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "baseline_mean_ms",
        "candidate_mean_ms",
        "speedup",
        "baseline_p50_ms",
        "candidate_p50_ms",
        "baseline_p95_ms",
        "candidate_p95_ms",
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
        "# NCNN 1x1 Direct Routing Candidate Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`",
        f"- Gate: `{report['gate_speedup']:.4f}x` tensor E2E speedup",
        f"- Measured speedup: `{row['speedup']:.4f}x`",
        "",
        "## Result",
        "",
        "| Metric | Baseline | Candidate |",
        "|---|---:|---:|",
        f"| mean ms | {row['baseline_mean_ms']:.4f} | {row['candidate_mean_ms']:.4f} |",
        f"| p50 ms | {row['baseline_p50_ms']:.4f} | {row['candidate_p50_ms']:.4f} |",
        f"| p95 ms | {row['baseline_p95_ms']:.4f} | {row['candidate_p95_ms']:.4f} |",
        "",
        "## Interpretation",
        "",
        "- This gate tests whether redirecting two promoted `pack8 + fp16sa + 1x1` shapes away from SGEMM helps the full NCNN model.",
        "- The candidate currently falls through to NCNN's existing generic packed direct convolution path. It is a routing probe, not the final custom BT-bypass kernel integration.",
        "- If this fails, the conclusion is not that 1x1 cannot be optimized; it means the existing generic direct path is not enough and a real shape-specific direct microkernel is required.",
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
    parser.add_argument("--out-json", default="results/json/ncnn_1x1_direct_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_1x1_direct_gate.csv")
    parser.add_argument("--md", default="docs/report/ncnn_1x1_direct_gate.md")
    parser.add_argument("--gate-speedup", type=float, default=1.02)
    args = parser.parse_args()

    baseline = load_json(Path(args.baseline_json))
    candidate = load_json(Path(args.candidate_json))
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
        "threads": candidate.get("threads", baseline.get("threads")),
        "runs": candidate.get("runs", baseline.get("runs")),
        "input_samples": candidate.get("input_samples", baseline.get("input_samples")),
    }
    decision_name = decision(speedup, args.gate_speedup, baseline_ms, candidate_ms)
    row["decision"] = decision_name
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision_name,
        "gate_speedup": args.gate_speedup,
        "row": row,
        "baseline": baseline,
        "candidate": candidate,
        "artifact_paths": {
            "baseline_json": args.baseline_json,
            "candidate_json": args.candidate_json,
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)
    write_md(Path(args.md), report)
    print(f"decision={decision_name}")
    print(f"speedup={speedup:.4f}")
    print(f"json={args.out_json}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

