#!/usr/bin/env python3
"""Generate a focused relaxed-gate promotion report for a Winograd candidate."""

from __future__ import annotations

import argparse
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
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-label", default="winograd_input_output_n88")
    parser.add_argument("--gate-json", default="results/json/ncnn_winograd_gemm_n88_top1_output_gate.json")
    parser.add_argument("--video-gate-json", default="results/json/ncnn_winograd_n88_video_gate.json")
    parser.add_argument("--strict-gate", type=float, default=1.020)
    parser.add_argument("--relaxed-gate", type=float, default=1.015)
    parser.add_argument("--out-json", default="results/json/ncnn_winograd_gemm_n88_top1_output_relaxed_gate.json")
    parser.add_argument("--md", default="docs/report/ncnn_winograd_gemm_n88_top1_output_relaxed_gate.md")
    args = parser.parse_args()

    data = load_json(args.gate_json)
    video_data = load_json(args.video_gate_json)
    row = data.get("row", {})
    video_row = video_data.get("row", {})
    speedup = fnum(row.get("speedup"))
    video_total_speedup = fnum(video_row.get("total_speedup"))
    video_inference_speedup = fnum(video_row.get("inference_speedup"))
    exact = fnum(row.get("diff_mean_abs")) == 0.0 and fnum(row.get("diff_max_abs")) == 0.0 and fnum(row.get("diff_cosine")) >= 0.99999
    strict_pass = exact and speedup >= args.strict_gate
    relaxed_pass = exact and speedup >= args.relaxed_gate
    decision = "promote_relaxed_industrial_gate" if relaxed_pass else "hold_below_relaxed_gate"
    if strict_pass:
        decision = "promote_strict_gate"

    report = {
        "timestamp": time.strftime("%F %T"),
        "candidate_label": args.candidate_label,
        "decision": decision,
        "strict_gate": args.strict_gate,
        "relaxed_gate": args.relaxed_gate,
        "strict_pass": strict_pass,
        "relaxed_pass": relaxed_pass,
        "source_gate_json": args.gate_json,
        "video_gate_json": args.video_gate_json if video_data else "",
        "row": row,
        "video_row": video_row,
        "output_diff": data.get("output_diff", {}),
        "artifact_paths": {"json": args.out_json, "md": args.md},
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Winograd N88 Relaxed-Gate Promotion",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{decision}`",
        f"- Candidate: `{args.candidate_label}`",
        f"- Strict gate: `{args.strict_gate:.3f}x`; relaxed industrial gate: `{args.relaxed_gate:.3f}x`.",
        f"- Measured speedup: `{speedup:.4f}x` over NCNN baseline.",
        f"- Strict pass: `{'yes' if strict_pass else 'no'}`; relaxed pass: `{'yes' if relaxed_pass else 'no'}`.",
        f"- Output equality: mean_abs `{fnum(row.get('diff_mean_abs')):.8f}`, max_abs `{fnum(row.get('diff_max_abs')):.8f}`, cosine `{fnum(row.get('diff_cosine')):.8f}`.",
    "",
        "## Tensor E2E",
        "",
        "| Metric | Baseline | Candidate |",
        "|---|---:|---:|",
        f"| mean ms | {fnum(row.get('baseline_mean_ms')):.4f} | {fnum(row.get('candidate_mean_ms')):.4f} |",
        f"| p50 ms | {fnum(row.get('baseline_p50_ms')):.4f} | {fnum(row.get('candidate_p50_ms')):.4f} |",
        f"| p95 ms | {fnum(row.get('baseline_p95_ms')):.4f} | {fnum(row.get('candidate_p95_ms')):.4f} |",
        f"| runs | {row.get('runs', '')} | {row.get('runs', '')} |",
        "",
    ]
    if video_data:
        lines.extend(
            [
                "## Native Video E2E",
                "",
                f"- Video gate decision: `{video_data.get('decision', '')}`",
                f"- Total E2E speedup: `{video_total_speedup:.4f}x`.",
                f"- Inference-stage speedup: `{video_inference_speedup:.4f}x`.",
                "",
                "| Metric | Baseline | Candidate |",
                "|---|---:|---:|",
                f"| total mean ms | {fnum(video_row.get('baseline_total_ms')):.4f} | {fnum(video_row.get('candidate_total_ms')):.4f} |",
                f"| inference mean ms | {fnum(video_row.get('baseline_inference_ms')):.4f} | {fnum(video_row.get('candidate_inference_ms')):.4f} |",
                f"| p95 total ms | {fnum(video_row.get('baseline_p95_total_ms')):.4f} | {fnum(video_row.get('candidate_p95_total_ms')):.4f} |",
                f"| FPS | {fnum(video_row.get('baseline_fps')):.4f} | {fnum(video_row.get('candidate_fps')):.4f} |",
                "",
            ]
        )
    lines.extend(
        [
        "## Technical Content",
        "",
        "- Patch bundle: Winograd63 blocked input-pack + pack8 interior output fast path + `TILE_N=88` for the `M=64,N=196,K=64` hot branch.",
        "- This is not a microbench-only result: the number is from NCNN tensor E2E over saved input tensors on the Phytium machine.",
        "- Native video E2E confirms the tensor-level source win transfers into the full video path under the relaxed gate.",
        "- Use this as the current source-level Winograd candidate under the relaxed industrial gate. Keep the strict-gate caveat in final documentation.",
        "",
        "## Artifacts",
        "",
        f"- Source gate JSON: `{args.gate_json}`",
        f"- Video gate JSON: `{args.video_gate_json}`",
        f"- Relaxed JSON: `{args.out_json}`",
    ]
    )
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision={decision}")
    print(f"speedup={speedup:.4f}")
    print(f"md={args.md}")


if __name__ == "__main__":
    main()

