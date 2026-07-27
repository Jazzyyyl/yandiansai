from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize protected mixed-INT8 NCNN speed-screen results.")
    parser.add_argument("--prepare-json", default="results/json/ncnn_mixed_int8_prepare.json")
    parser.add_argument("--baseline-json", default="results/json/mixed_int8_baseline_native_e2e_100f.json")
    parser.add_argument("--variant", action="append", default=[], help="name:e2e_json")
    parser.add_argument("--speed-gate", type=float, default=1.05)
    parser.add_argument("--candidate-retention-gate", type=float, default=0.90)
    parser.add_argument("--json", default="results/json/ncnn_mixed_int8_summary.json")
    parser.add_argument("--md", default="docs/report/ncnn_mixed_precision_search.md")
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def best_row(report: Dict[str, Any]) -> Dict[str, Any]:
    rows = report.get("rows") or []
    if rows:
        return min(rows, key=lambda row: float(row.get("total_mean_ms", 1e18) or 1e18))
    return report.get("best") or {}


def total_ms(row: Dict[str, Any]) -> float:
    if "total_mean_ms" in row:
        return float(row.get("total_mean_ms") or 0.0)
    return float(row.get("timing", {}).get("total", {}).get("mean_ms") or 0.0)


def inference_ms(row: Dict[str, Any]) -> float:
    if "inference_mean_ms" in row:
        return float(row.get("inference_mean_ms") or 0.0)
    return float(row.get("timing", {}).get("inference", {}).get("mean_ms") or 0.0)


def parse_variant(raw: str) -> tuple[str, str]:
    if ":" not in raw:
        raise ValueError(f"invalid --variant: {raw}")
    name, path = raw.split(":", 1)
    return name.strip(), path.strip()


def main() -> None:
    args = parse_args()
    prepare = load_json(args.prepare_json)
    prepared_by_name = {row["variant"]: row for row in prepare.get("variants", [])}

    baseline_report = load_json(args.baseline_json)
    baseline = best_row(baseline_report)
    baseline_total = total_ms(baseline)
    baseline_infer = inference_ms(baseline)
    baseline_candidates = float(baseline.get("mean_candidates", 0.0) or 0.0)
    baseline_kept = float(baseline.get("mean_kept", 0.0) or 0.0)

    rows: List[Dict[str, Any]] = []
    for raw in args.variant:
        name, path = parse_variant(raw)
        report = load_json(path)
        row = best_row(report)
        current_total = total_ms(row)
        current_infer = inference_ms(row)
        candidates = float(row.get("mean_candidates", 0.0) or 0.0)
        kept = float(row.get("mean_kept", 0.0) or 0.0)
        speedup = baseline_total / current_total if baseline_total > 0.0 and current_total > 0.0 else 0.0
        infer_speedup = baseline_infer / current_infer if baseline_infer > 0.0 and current_infer > 0.0 else 0.0
        candidate_retention = candidates / baseline_candidates if baseline_candidates > 0.0 else 0.0
        keep_retention = kept / baseline_kept if baseline_kept > 0.0 else 0.0
        speed_gate = speedup >= args.speed_gate
        retention_gate = candidate_retention >= args.candidate_retention_gate
        prepared = prepared_by_name.get(name, {})
        rows.append(
            {
                "variant": name,
                "layers": prepared.get("layers", []),
                "quantized_convolutions": prepared.get("quantized_convolutions", 0),
                "e2e_json": path,
                "out_dir": prepared.get("out_dir", ""),
                "total_ms": current_total,
                "inference_ms": current_infer,
                "fps": float(row.get("fps_mean", 0.0) or (1000.0 / current_total if current_total > 0.0 else 0.0)),
                "mean_candidates": candidates,
                "mean_kept": kept,
                "speedup_vs_baseline": speedup,
                "inference_speedup_vs_baseline": infer_speedup,
                "candidate_retention": candidate_retention,
                "keep_retention": keep_retention,
                "speed_gate": "pass" if speed_gate else "fail",
                "retention_gate": "pass" if retention_gate else "fail",
                "decision": "continue_to_accuracy_gate" if speed_gate and retention_gate else "reject_before_accuracy_gate",
            }
        )

    best = max(rows, key=lambda row: float(row.get("speedup_vs_baseline", 0.0))) if rows else {}
    any_continue = any(row["decision"] == "continue_to_accuracy_gate" for row in rows)
    decision = "continue_to_subset_accuracy_gate" if any_continue else "reject_mixed_int8_before_accuracy"

    summary = {
        "timestamp": time.strftime("%F %T"),
        "prepare_json": args.prepare_json,
        "baseline_json": args.baseline_json,
        "baseline_total_ms": baseline_total,
        "baseline_inference_ms": baseline_infer,
        "baseline_mean_candidates": baseline_candidates,
        "baseline_mean_kept": baseline_kept,
        "speed_gate_threshold": args.speed_gate,
        "candidate_retention_gate": args.candidate_retention_gate,
        "variants": rows,
        "best_variant": best,
        "decision": decision,
    }

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# NCNN Protected Mixed-Precision Search",
        "",
        f"Updated: {summary['timestamp']}",
        "",
        "## Scope",
        "",
        "- Experiment: generate NCNN mixed-INT8 models by filtering the calibration table to P37 viable Conv islands only.",
        "- Protected FP32 layers: stem, detection head, attention/C2PSA, depthwise layers, and isolated-crashing Conv shapes.",
        f"- Speed gate: native tensor E2E speedup >= `{args.speed_gate:.3f}x`.",
        f"- Candidate-retention gate: mean candidate count >= `{args.candidate_retention_gate:.2f}` of FP32 baseline.",
        "",
        "## Baseline",
        "",
        f"- Baseline JSON: `{args.baseline_json}`",
        f"- Baseline total: `{baseline_total:.3f}` ms/frame",
        f"- Baseline inference: `{baseline_infer:.3f}` ms/frame",
        f"- Baseline candidates / kept: `{baseline_candidates:.2f}` / `{baseline_kept:.2f}`",
        "",
        "## Results",
        "",
        "| Variant | INT8 Convs | Layers | Total ms | Inference ms | FPS | Candidates | Kept | Speedup | Candidate Retention | Gate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda item: float(item.get("speedup_vs_baseline", 0.0)), reverse=True):
        layers = ",".join(row.get("layers", []))
        gate = "pass" if row["decision"] == "continue_to_accuracy_gate" else "fail"
        lines.append(
            f"| {row['variant']} | {int(row['quantized_convolutions'])} | `{layers}` | "
            f"{row['total_ms']:.3f} | {row['inference_ms']:.3f} | {row['fps']:.2f} | "
            f"{row['mean_candidates']:.2f} | {row['mean_kept']:.2f} | "
            f"{row['speedup_vs_baseline']:.4f}x | {row['candidate_retention']:.4f} | {gate} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{decision}`.",
        ]
    )
    if decision == "continue_to_subset_accuracy_gate":
        winners = ", ".join(row["variant"] for row in rows if row["decision"] == "continue_to_accuracy_gate")
        lines.append(f"- Speed-screen winners should next run COCO subset-500 mAP: `{winners}`.")
    else:
        lines.append("- No mixed-INT8 variant passes the native E2E speed and candidate-retention gates, so COCO mAP is skipped for this round.")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Prepare JSON: `{args.prepare_json}`",
            f"- Summary JSON: `{args.json}`",
        ]
    )
    for row in rows:
        lines.append(f"- {row['variant']} E2E JSON: `{row['e2e_json']}`")

    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")
    print(f"mixed int8 summary json: {args.json}")
    print(f"mixed int8 report: {args.md}")
    print(f"decision: {decision}")


if __name__ == "__main__":
    main()

