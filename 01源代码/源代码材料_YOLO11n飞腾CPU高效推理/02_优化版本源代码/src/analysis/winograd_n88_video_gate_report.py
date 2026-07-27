#!/usr/bin/env python3
"""Compare baseline and Winograd N88 candidate on native video E2E results."""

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


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def best_row(data: dict[str, Any]) -> dict[str, Any]:
    rows = data.get("rows", [])
    if not rows:
        return {}
    return min(rows, key=lambda r: fnum(r.get("total_mean_ms"), 1e18))


def speedup(base: float, cand: float) -> float:
    return base / cand if base > 0.0 and cand > 0.0 else 0.0


def write_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-json", default="results/json/ncnn_winograd_n88_video_baseline.json")
    parser.add_argument("--candidate-json", default="results/json/ncnn_winograd_n88_video_candidate.json")
    parser.add_argument("--tensor-gate-json", default="results/json/ncnn_winograd_gemm_n88_top1_output_gate.json")
    parser.add_argument("--relaxed-total-gate", type=float, default=1.005)
    parser.add_argument("--inference-gate", type=float, default=1.010)
    parser.add_argument("--out-json", default="results/json/ncnn_winograd_n88_video_gate.json")
    parser.add_argument("--csv", default="results/raw_csv/ncnn_winograd_n88_video_gate.csv")
    parser.add_argument("--md", default="docs/report/ncnn_winograd_n88_video_gate.md")
    args = parser.parse_args()

    base = load_json(args.baseline_json)
    cand = load_json(args.candidate_json)
    tensor_gate = load_json(args.tensor_gate_json) if Path(args.tensor_gate_json).exists() else {}
    b = best_row(base)
    c = best_row(cand)
    total_speedup = speedup(fnum(b.get("total_mean_ms")), fnum(c.get("total_mean_ms")))
    infer_speedup = speedup(fnum(b.get("inference_mean_ms")), fnum(c.get("inference_mean_ms")))
    decode_speedup = speedup(fnum(b.get("decode_mean_ms")), fnum(c.get("decode_mean_ms")))
    decision = "hold_video_e2e_not_transferred"
    if total_speedup >= args.relaxed_total_gate:
        decision = "promote_video_e2e_relaxed_total_gate"
    elif infer_speedup >= args.inference_gate:
        decision = "promote_inference_stage_only_video_total_diluted"

    row = {
        "decision": decision,
        "baseline_total_ms": fnum(b.get("total_mean_ms")),
        "candidate_total_ms": fnum(c.get("total_mean_ms")),
        "total_speedup": total_speedup,
        "baseline_inference_ms": fnum(b.get("inference_mean_ms")),
        "candidate_inference_ms": fnum(c.get("inference_mean_ms")),
        "inference_speedup": infer_speedup,
        "baseline_decode_ms": fnum(b.get("decode_mean_ms")),
        "candidate_decode_ms": fnum(c.get("decode_mean_ms")),
        "decode_speedup": decode_speedup,
        "baseline_p95_total_ms": fnum(b.get("total_p95_ms")),
        "candidate_p95_total_ms": fnum(c.get("total_p95_ms")),
        "baseline_fps": fnum(b.get("fps_mean")),
        "candidate_fps": fnum(c.get("fps_mean")),
        "baseline_output_video": str(b.get("output_video", "")),
        "candidate_output_video": str(c.get("output_video", "")),
        "tensor_speedup": fnum(tensor_gate.get("row", {}).get("speedup")),
        "tensor_diff_mean_abs": fnum(tensor_gate.get("row", {}).get("diff_mean_abs")),
        "tensor_diff_max_abs": fnum(tensor_gate.get("row", {}).get("diff_max_abs")),
        "tensor_diff_cosine": fnum(tensor_gate.get("row", {}).get("diff_cosine")),
    }
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "gates": {
            "relaxed_total_speedup": args.relaxed_total_gate,
            "inference_stage_speedup": args.inference_gate,
        },
        "row": row,
        "baseline": b,
        "candidate": c,
        "tensor_gate": tensor_gate,
        "artifact_paths": {"json": args.out_json, "csv": args.csv, "md": args.md},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), row)

    lines = [
        "# Winograd N88 Native Video E2E Gate",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision}`",
        f"- Total relaxed gate: `{args.relaxed_total_gate:.3f}x`; measured `{total_speedup:.4f}x`.",
        f"- Inference-stage gate: `{args.inference_gate:.3f}x`; measured `{infer_speedup:.4f}x`.",
        f"- Tensor E2E source gate: `{row['tensor_speedup']:.4f}x`, diff mean/max/cosine `{row['tensor_diff_mean_abs']:.8f}` / `{row['tensor_diff_max_abs']:.8f}` / `{row['tensor_diff_cosine']:.8f}`.",
        "",
        "## Video E2E",
        "",
        "| Metric | Baseline | N88 candidate | Speedup |",
        "|---|---:|---:|---:|",
        f"| total mean ms | {row['baseline_total_ms']:.4f} | {row['candidate_total_ms']:.4f} | {total_speedup:.4f}x |",
        f"| inference mean ms | {row['baseline_inference_ms']:.4f} | {row['candidate_inference_ms']:.4f} | {infer_speedup:.4f}x |",
        f"| decode mean ms | {row['baseline_decode_ms']:.4f} | {row['candidate_decode_ms']:.4f} | {decode_speedup:.4f}x |",
        f"| total p95 ms | {row['baseline_p95_total_ms']:.4f} | {row['candidate_p95_total_ms']:.4f} | - |",
        f"| FPS | {row['baseline_fps']:.4f} | {row['candidate_fps']:.4f} | - |",
        "",
        "## Interpretation",
        "",
        "- This gate checks whether the tensor-level Winograd N88 source optimization survives the full native video path.",
        "- Because the full video loop includes decode/read, preprocessing, YOLO decode, NMS, drawing, and encode/write, total E2E speedup can be smaller than tensor inference speedup.",
        "- The tensor gate remains the primary source-level evidence; the video gate is a transfer check.",
        "",
        "## Artifacts",
        "",
        f"- Baseline JSON: `{args.baseline_json}`",
        f"- Candidate JSON: `{args.candidate_json}`",
        f"- Summary JSON: `{args.out_json}`",
        f"- CSV: `{args.csv}`",
        f"- Baseline output video: `{row['baseline_output_video']}`",
        f"- Candidate output video: `{row['candidate_output_video']}`",
    ]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision={decision}")
    print(f"total_speedup={total_speedup:.4f} inference_speedup={infer_speedup:.4f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

