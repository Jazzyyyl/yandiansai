from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize NCNN attention/C2PSA ablation speed-screen results.")
    parser.add_argument("--baseline-json", default="results/json/attention_ablation_baseline_native_e2e_100f.json")
    parser.add_argument("--variant", action="append", default=[], help="name:rewrite_json:e2e_json")
    parser.add_argument("--speed-gate", type=float, default=1.03)
    parser.add_argument("--candidate-retention-gate", type=float, default=0.50)
    parser.add_argument("--json", default="results/json/attention_ablation_summary.json")
    parser.add_argument("--md", default="docs/report/attention_ablation_exploration.md")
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


def parse_variant(raw: str) -> tuple[str, str, str]:
    parts = raw.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"invalid --variant: {raw}")
    return parts[0].strip(), parts[1].strip(), parts[2].strip()


def main() -> None:
    args = parse_args()
    baseline_report = load_json(args.baseline_json)
    baseline = best_row(baseline_report)
    baseline_total = total_ms(baseline)
    baseline_infer = inference_ms(baseline)
    baseline_candidates = float(baseline.get("mean_candidates", 0.0) or 0.0)
    baseline_kept = float(baseline.get("mean_kept", 0.0) or 0.0)

    rows: List[Dict[str, Any]] = []
    for raw in args.variant:
        name, rewrite_path, e2e_path = parse_variant(raw)
        rewrite = load_json(rewrite_path)
        report = load_json(e2e_path)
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
        rows.append(
            {
                "variant": name,
                "rewrite_json": rewrite_path,
                "e2e_json": e2e_path,
                "description": rewrite.get("description", ""),
                "removed_path": rewrite.get("removed_path", ""),
                "target_layer": rewrite.get("target_layer", ""),
                "out_dir": rewrite.get("out_dir", ""),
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

    any_continue = any(row["decision"] == "continue_to_accuracy_gate" for row in rows)
    decision = "continue_to_subset_accuracy_gate" if any_continue else "reject_attention_ablation_before_accuracy"
    best = max(rows, key=lambda row: float(row.get("speedup_vs_baseline", 0.0))) if rows else {}
    summary = {
        "timestamp": time.strftime("%F %T"),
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
        "# Attention/C2PSA Ablation Exploration",
        "",
        f"Updated: {summary['timestamp']}",
        "",
        "## Scope",
        "",
        "- Experiment: no-training NCNN graph rewrites around the C2PSA attention-like block.",
        "- Purpose: measure a speed lower bound before spending time on accuracy recovery or distillation.",
        f"- Speed gate: native tensor E2E speedup >= `{args.speed_gate:.3f}x`.",
        f"- Candidate-retention smoke gate: mean candidate count >= `{args.candidate_retention_gate:.2f}` of baseline.",
        "",
        "## Baseline",
        "",
        f"- Baseline total: `{baseline_total:.3f}` ms/frame",
        f"- Baseline inference: `{baseline_infer:.3f}` ms/frame",
        f"- Baseline candidates / kept: `{baseline_candidates:.2f}` / `{baseline_kept:.2f}`",
        "",
        "## Results",
        "",
        "| Variant | Target | Total ms | Inference ms | FPS | Candidates | Kept | Speedup | Candidate Retention | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda item: float(item.get("speedup_vs_baseline", 0.0)), reverse=True):
        gate = "pass" if row["decision"] == "continue_to_accuracy_gate" else "fail"
        lines.append(
            f"| {row['variant']} | `{row['target_layer']}` | {row['total_ms']:.3f} | {row['inference_ms']:.3f} | "
            f"{row['fps']:.2f} | {row['mean_candidates']:.2f} | {row['mean_kept']:.2f} | "
            f"{row['speedup_vs_baseline']:.4f}x | {row['candidate_retention']:.4f} | {gate} |"
        )
    lines.extend(["", "## Variant Notes", ""])
    for row in rows:
        lines.append(f"- `{row['variant']}`: {row['description']} Removed path: `{row['removed_path']}`.")
    lines.extend(["", "## Decision", "", f"- Decision: `{decision}`."])
    if decision == "continue_to_subset_accuracy_gate":
        winners = ", ".join(row["variant"] for row in rows if row["decision"] == "continue_to_accuracy_gate")
        lines.append(f"- Speed-screen winners should next run COCO subset-500 mAP: `{winners}`.")
    else:
        lines.append("- No attention ablation passes both speed and smoke gates, so COCO mAP is skipped for this round.")
    lines.extend(["", "## Evidence", "", f"- Summary JSON: `{args.json}`", f"- Baseline JSON: `{args.baseline_json}`"])
    for row in rows:
        lines.append(f"- {row['variant']} rewrite JSON: `{row['rewrite_json']}`")
        lines.append(f"- {row['variant']} E2E JSON: `{row['e2e_json']}`")

    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")
    print(f"attention ablation summary json: {args.json}")
    print(f"attention ablation report: {args.md}")
    print(f"decision: {decision}")


if __name__ == "__main__":
    main()

