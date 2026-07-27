from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FastSiLU LUT fused activation speed experiments.")
    parser.add_argument("--baseline-json", default="results/json/fastsilu_lut_baseline_native_e2e_100f.json")
    parser.add_argument("--variant", action="append", required=True, help="name:rewrite_json:e2e_json")
    parser.add_argument("--activation-search-json", default="results/json/fastsilu_approx_search.json")
    parser.add_argument("--speed-gate", type=float, default=1.05)
    parser.add_argument("--json", default="results/json/fastsilu_lut_summary.json")
    parser.add_argument("--md", default="docs/report/fastsilu_lut_operator.md")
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


def best_activation_candidate(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    data = load_json(p)
    rows = data.get("rows", [])
    return rows[0] if rows else {}


def main() -> None:
    args = parse_args()
    baseline = load_json(args.baseline_json)
    baseline_best = best_row(baseline)
    baseline_total = row_metric(baseline_best, "total_mean_ms")
    baseline_infer = row_metric(baseline_best, "inference_mean_ms")
    activation_best = best_activation_candidate(args.activation_search_json)

    rows: List[Dict[str, Any]] = []
    for raw in args.variant:
        spec = parse_variant(raw)
        rewrite = load_json(spec["rewrite_json"])
        e2e = load_json(spec["e2e_json"])
        best = best_row(e2e)
        total = row_metric(best, "total_mean_ms")
        infer = row_metric(best, "inference_mean_ms")
        speedup = baseline_total / total if total > 0.0 else 0.0
        infer_speedup = baseline_infer / infer if infer > 0.0 else 0.0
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
                "activation": rewrite.get("activation", "FastSiLU-LUT512"),
                "activation_params": rewrite.get("activation_params", {}),
            }
        )
    rows.sort(key=lambda r: (-float(r["speedup_vs_baseline"]), float(r["total_ms"])))
    best_variant = rows[0] if rows else {}
    decision = "continue_to_accuracy_gate" if best_variant and best_variant.get("speed_gate") == "pass" else "reject_before_accuracy_gate"

    payload = {
        "timestamp": time.strftime("%F %T"),
        "baseline_json": args.baseline_json,
        "baseline_total_ms": baseline_total,
        "baseline_inference_ms": baseline_infer,
        "activation_search_json": args.activation_search_json,
        "activation_best": activation_best,
        "speed_gate_threshold": args.speed_gate,
        "variants": rows,
        "best_variant": best_variant,
        "decision": decision,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# FastSiLU LUT Operator Exploration",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Scope",
        "",
        "- Experiment: rewrite safe `Convolution -> Swish` chains into fused NCNN `Convolution` with custom `activation_type=8` FastSiLU LUT.",
        "- Activation candidate: LUT-512 over [-4, 8] with negative-tail saturation to 0 and positive-tail identity.",
        "- Accuracy validation is allowed only if speed sanity passes.",
        f"- Speed gate: native tensor E2E speedup >= `{args.speed_gate:.3f}x`.",
        "",
        "## Activation-Space Evidence",
        "",
    ]
    if activation_best:
        lines.extend(
            [
                f"- Best activation candidate: `{activation_best.get('name')}`",
                f"- mean abs error: `{float(activation_best.get('mean_abs', 0.0)):.8f}`",
                f"- p99 abs error: `{float(activation_best.get('p99_abs', 0.0)):.8f}`",
                f"- max abs error: `{float(activation_best.get('max_abs', 0.0)):.8f}`",
            ]
        )
    else:
        lines.append("- Activation search evidence not found.")
    lines.extend(
        [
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
    )
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['fused_count']} | {row['total_ms']:.3f} | {row['inference_ms']:.3f} | "
            f"{row['fps']:.2f} | {row['mean_candidates']:.2f} | {row['mean_kept']:.2f} | "
            f"{row['speedup_vs_baseline']:.4f}x | {row['inference_speedup_vs_baseline']:.4f}x | {row['speed_gate']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{decision}`.",
        ]
    )
    if decision == "continue_to_accuracy_gate":
        lines.append("- The best FastSiLU LUT variant passes speed sanity. Next step: implement a compatible mAP gate or native COCO evaluator before promotion.")
    else:
        lines.append("- FastSiLU LUT is rejected before COCO mAP because the current native fused implementation does not pass the speed gate.")
    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Summary JSON: `{args.json}`",
            f"- Activation search JSON: `{args.activation_search_json}`",
        ]
    )
    for row in rows:
        lines.append(f"- {row['name']} rewrite: `{row['rewrite_json']}`")
        lines.append(f"- {row['name']} E2E: `{row['e2e_json']}`")
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"decision: {decision}")
    print(f"wrote json: {args.json}")
    print(f"wrote md: {args.md}")


if __name__ == "__main__":
    main()

