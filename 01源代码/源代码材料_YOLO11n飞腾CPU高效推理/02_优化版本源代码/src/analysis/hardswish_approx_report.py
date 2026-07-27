from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize HardSwish approximation speed sanity experiments.")
    parser.add_argument("--baseline-json", default="results/json/hardswish_approx_baseline_native_e2e_100f.json")
    parser.add_argument("--variant", action="append", required=True, help="name:rewrite_json:e2e_json")
    parser.add_argument("--speed-gate", type=float, default=1.05)
    parser.add_argument("--accuracy-json", default="", help="Optional validation JSON for the best promoted variant.")
    parser.add_argument("--accuracy-variant", action="append", default=[], help="Optional name:validation_json pair.")
    parser.add_argument("--baseline-accuracy-json", default="", help="Optional baseline validation JSON.")
    parser.add_argument("--map50-loss-gate", type=float, default=0.010)
    parser.add_argument("--map5095-loss-gate", type=float, default=0.015)
    parser.add_argument("--json", default="results/json/hardswish_approx_summary.json")
    parser.add_argument("--md", default="docs/report/hardswish_approx_operator.md")
    return parser.parse_args()


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def best_row(e2e: Dict[str, Any]) -> Dict[str, Any]:
    if "best" in e2e and e2e["best"]:
        return e2e["best"]
    rows = e2e.get("rows", [])
    return min(rows, key=lambda r: float(r.get("total_mean_ms", 1e18))) if rows else {}


def row_metric(row: Dict[str, Any], name: str) -> float:
    try:
        return float(row.get(name, 0.0) or 0.0)
    except Exception:
        return 0.0


def parse_variant(raw: str) -> Dict[str, str]:
    parts = raw.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"variant must be name:rewrite_json:e2e_json: {raw}")
    return {"name": parts[0], "rewrite_json": parts[1], "e2e_json": parts[2]}


def parse_accuracy_variant(raw: str) -> Dict[str, str]:
    parts = raw.split(":", 1)
    if len(parts) != 2:
        raise ValueError(f"accuracy variant must be name:validation_json: {raw}")
    return {"name": parts[0], "accuracy_json": parts[1]}


def main() -> None:
    args = parse_args()
    baseline = load_json(args.baseline_json)
    baseline_best = best_row(baseline)
    baseline_total = row_metric(baseline_best, "total_mean_ms")
    baseline_infer = row_metric(baseline_best, "inference_mean_ms")

    rows: List[Dict[str, Any]] = []
    for raw in args.variant:
        spec = parse_variant(raw)
        rewrite = load_json(spec["rewrite_json"])
        e2e = load_json(spec["e2e_json"])
        best = best_row(e2e)
        total = row_metric(best, "total_mean_ms")
        infer = row_metric(best, "inference_mean_ms")
        speedup = baseline_total / total if total > 0 else 0.0
        infer_speedup = baseline_infer / infer if infer > 0 else 0.0
        rows.append(
            {
                "name": spec["name"],
                "rewrite_json": spec["rewrite_json"],
                "e2e_json": spec["e2e_json"],
                "fused_count": int(rewrite.get("fused_count", 0)),
                "total_ms": total,
                "inference_ms": infer,
                "fps": row_metric(best, "fps_mean"),
                "mean_candidates": row_metric(best, "mean_candidates"),
                "mean_kept": row_metric(best, "mean_kept"),
                "speedup_vs_baseline": speedup,
                "inference_speedup_vs_baseline": infer_speedup,
                "speed_gate": "pass" if speedup >= args.speed_gate else "fail",
                "activation": rewrite.get("activation", "HardSwish"),
                "activation_params": rewrite.get("activation_params", {}),
            }
        )

    rows.sort(key=lambda r: (-float(r["speedup_vs_baseline"]), float(r["total_ms"])))
    best_variant = rows[0] if rows else {}
    speed_promoted = bool(best_variant) and best_variant.get("speed_gate") == "pass"
    baseline_accuracy: Dict[str, Any] = {}
    if args.baseline_accuracy_json and Path(args.baseline_accuracy_json).exists():
        baseline_accuracy = load_json(args.baseline_accuracy_json)

    accuracy_by_name: Dict[str, Dict[str, Any]] = {}
    for raw in args.accuracy_variant:
        spec = parse_accuracy_variant(raw)
        if Path(spec["accuracy_json"]).exists():
            accuracy_by_name[spec["name"]] = {"json": spec["accuracy_json"], "metrics": load_json(spec["accuracy_json"])}
    if args.accuracy_json and Path(args.accuracy_json).exists() and best_variant:
        accuracy_by_name.setdefault(best_variant["name"], {"json": args.accuracy_json, "metrics": load_json(args.accuracy_json)})

    for row in rows:
        acc_payload = accuracy_by_name.get(row["name"], {})
        metrics = acc_payload.get("metrics", {})
        if metrics and baseline_accuracy:
            map50_loss = float(baseline_accuracy.get("map50", 0.0)) - float(metrics.get("map50", 0.0))
            map5095_loss = float(baseline_accuracy.get("map5095", 0.0)) - float(metrics.get("map5095", 0.0))
            gate = "pass" if map50_loss <= args.map50_loss_gate and map5095_loss <= args.map5095_loss_gate else "fail"
            row["accuracy"] = {
                "json": acc_payload.get("json", ""),
                "map50": metrics.get("map50"),
                "map5095": metrics.get("map5095"),
                "map50_loss": map50_loss,
                "map5095_loss": map5095_loss,
                "gate": gate,
            }
        else:
            row["accuracy"] = {"gate": "not_run"}

    passed_rows = [row for row in rows if row.get("speed_gate") == "pass" and row.get("accuracy", {}).get("gate") == "pass"]
    if speed_promoted and accuracy_by_name and not passed_rows:
        decision = "reject_after_accuracy_gate"
    elif speed_promoted and not accuracy_by_name:
        decision = "continue_to_subset_accuracy"
    elif passed_rows:
        decision = "continue_to_next_accuracy_stage"
    else:
        decision = "reject_before_accuracy_gate"
    payload = {
        "timestamp": time.strftime("%F %T"),
        "baseline_json": args.baseline_json,
        "baseline_total_ms": baseline_total,
        "baseline_inference_ms": baseline_infer,
        "speed_gate_threshold": args.speed_gate,
        "variants": rows,
        "best_variant": best_variant,
        "accuracy_json": args.accuracy_json,
        "baseline_accuracy_json": args.baseline_accuracy_json,
        "accuracy": {
            "baseline_map50": baseline_accuracy.get("map50"),
            "baseline_map5095": baseline_accuracy.get("map5095"),
            "variants": {name: payload for name, payload in accuracy_by_name.items()},
            "map50_loss_gate": args.map50_loss_gate,
            "map5095_loss_gate": args.map5095_loss_gate,
        },
        "decision": decision,
    }

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# HardSwish Approximation Operator Exploration",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        "- Experiment: rewrite safe `Convolution -> Swish` chains into fused NCNN `Convolution` with `activation_type=6` HardSwish.",
        "- This is an approximation, not a lossless transform. Accuracy validation is allowed only if speed sanity passes.",
        f"- Speed gate: native tensor E2E speedup >= `{args.speed_gate:.3f}x`.",
        f"- Accuracy gate: mAP50 loss <= `{args.map50_loss_gate:.3f}`, mAP50-95 loss <= `{args.map5095_loss_gate:.3f}`.",
        "",
        "## Baseline",
        "",
        f"- Baseline JSON: `{args.baseline_json}`",
        f"- Baseline total: `{baseline_total:.3f}` ms/frame",
        f"- Baseline inference: `{baseline_infer:.3f}` ms/frame",
        "",
        "## Results",
        "",
        "| Variant | Fused Pairs | Total ms | Inference ms | FPS | Candidates | Kept | Speedup | Inference Speedup | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['fused_count']} | {row['total_ms']:.3f} | {row['inference_ms']:.3f} | "
            f"{row['fps']:.2f} | {row['mean_candidates']:.2f} | {row['mean_kept']:.2f} | "
            f"{row['speedup_vs_baseline']:.4f}x | {row['inference_speedup_vs_baseline']:.4f}x | {row['speed_gate']} |"
        )
    if accuracy_by_name and baseline_accuracy:
        lines.extend(
            [
                "",
                "## Subset Accuracy Gate",
                "",
                "| Route | mAP50 | mAP50-95 | Loss mAP50 | Loss mAP50-95 | Speed Gate | Accuracy Gate |",
                "|---|---:|---:|---:|---:|---|---|",
                f"| Baseline | {float(baseline_accuracy.get('map50', 0.0)):.4f} | {float(baseline_accuracy.get('map5095', 0.0)):.4f} |",
            ]
        )
        # Fix the baseline row to match the extended table.
        lines[-1] = (
            f"| Baseline | {float(baseline_accuracy.get('map50', 0.0)):.4f} | "
            f"{float(baseline_accuracy.get('map5095', 0.0)):.4f} | 0.0000 | 0.0000 | - | - |"
        )
        for row in rows:
            acc = row.get("accuracy", {})
            if acc.get("gate") == "not_run":
                continue
            lines.append(
                f"| HardSwish {row['name']} | {float(acc.get('map50', 0.0)):.4f} | "
                f"{float(acc.get('map5095', 0.0)):.4f} | {float(acc.get('map50_loss', 0.0)):.4f} | "
                f"{float(acc.get('map5095_loss', 0.0)):.4f} | {row.get('speed_gate')} | {acc.get('gate')} |"
            )
        lines.extend(["", "## Decision", ""])
    else:
        lines.extend(["", "## Decision", ""])
    if decision == "continue_to_subset_accuracy":
        lines.append(f"- Decision: continue the best variant `{best_variant['name']}` to COCO subset accuracy validation.")
    elif decision == "continue_to_next_accuracy_stage":
        lines.append(f"- Decision: `{best_variant['name']}` passes speed and subset accuracy gates; continue to the next accuracy stage.")
    elif decision == "reject_after_accuracy_gate":
        lines.append("- Decision: reject HardSwish approximation after subset accuracy validation. Speed improves, but mAP loss is too large.")
    else:
        lines.append("- Decision: reject HardSwish approximation before COCO accuracy validation because no variant passes the speed gate.")
    lines.extend(
        [
            "- If a future lower-level approximation kernel changes speed, rerun this same gate before any mAP claim.",
            "",
            "## Evidence",
            "",
            f"- Summary JSON: `{args.json}`",
        ]
    )
    for row in rows:
        lines.append(f"- {row['name']} rewrite: `{row['rewrite_json']}`")
        lines.append(f"- {row['name']} E2E: `{row['e2e_json']}`")
    if args.accuracy_json:
        lines.append(f"- Accuracy JSON: `{args.accuracy_json}`")
    if args.baseline_accuracy_json:
        lines.append(f"- Baseline accuracy JSON: `{args.baseline_accuracy_json}`")
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision: {payload['decision']}")
    print(f"wrote json: {args.json}")
    print(f"wrote md: {args.md}")


if __name__ == "__main__":
    main()

