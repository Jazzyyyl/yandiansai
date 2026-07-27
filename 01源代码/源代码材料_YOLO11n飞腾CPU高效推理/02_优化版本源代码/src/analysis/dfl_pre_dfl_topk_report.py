from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize pre-DFL top-k candidate pruning experiments")
    parser.add_argument("--consistency", default="results/json/dfl_pre_dfl_topk1000_tail_consistency.json")
    parser.add_argument("--conf001-off", default="results/json/dfl_pre_dfl_topk_off_conf001_tensor_e2e.json")
    parser.add_argument("--conf001-topk32", default="results/json/dfl_pre_dfl_topk32_conf001_tensor_e2e.json")
    parser.add_argument("--conf0001-off", default="results/json/dfl_pre_dfl_topk_off_conf0001_tensor_e2e.json")
    parser.add_argument("--conf0001-topk8", default="results/json/dfl_pre_dfl_topk8_conf0001_tensor_e2e.json")
    parser.add_argument("--json", default="results/json/dfl_pre_dfl_topk_experiment.json")
    parser.add_argument("--md", default="docs/report/dfl_pre_dfl_topk_experiment.md")
    return parser.parse_args()


def load(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def best(path: str) -> dict[str, Any]:
    data = load(path)
    row = data.get("best") or (data.get("rows") or [{}])[0]
    return row if isinstance(row, dict) else {}


def f(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


def compare(label: str, baseline: dict[str, Any], candidate: dict[str, Any], topk: str) -> dict[str, Any]:
    return {
        "label": label,
        "topk": topk,
        "conf": f(candidate, "conf"),
        "baseline_decode_ms": f(baseline, "decode_mean_ms"),
        "candidate_decode_ms": f(candidate, "decode_mean_ms"),
        "decode_speedup": ratio(f(baseline, "decode_mean_ms"), f(candidate, "decode_mean_ms")),
        "baseline_post_ms": f(baseline, "postprocess_mean_ms"),
        "candidate_post_ms": f(candidate, "postprocess_mean_ms"),
        "postprocess_speedup": ratio(f(baseline, "postprocess_mean_ms"), f(candidate, "postprocess_mean_ms")),
        "baseline_total_ms": f(baseline, "total_mean_ms"),
        "candidate_total_ms": f(candidate, "total_mean_ms"),
        "total_speedup": ratio(f(baseline, "total_mean_ms"), f(candidate, "total_mean_ms")),
        "baseline_candidates": f(baseline, "mean_candidates"),
        "candidate_candidates": f(candidate, "mean_candidates"),
        "candidate_reduction_pct": (
            (f(baseline, "mean_candidates") - f(candidate, "mean_candidates")) / f(baseline, "mean_candidates") * 100.0
            if f(baseline, "mean_candidates") > 0
            else 0.0
        ),
        "baseline_kept": f(baseline, "mean_kept"),
        "candidate_kept": f(candidate, "mean_kept"),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    consistency = load(args.consistency)
    csum = consistency.get("summary", {})
    conf001_off = best(args.conf001_off)
    conf001_topk32 = best(args.conf001_topk32)
    conf0001_off = best(args.conf0001_off)
    conf0001_topk8 = best(args.conf0001_topk8)
    comparisons = [
        compare("normal_low_conf_topk32", conf001_off, conf001_topk32, "32 per level"),
        compare("stress_low_conf_topk8", conf0001_off, conf0001_topk8, "8 per level"),
    ]
    stress = comparisons[-1]
    class_mismatch = csum.get("class_mismatch_candidates")
    class_mismatch = 0 if class_mismatch is None else int(class_mismatch)
    if (
        csum.get("match_ratio_vs_min_count") == 1.0
        and class_mismatch == 0
        and stress["postprocess_speedup"] >= 1.05
        and stress["total_speedup"] < 1.02
    ):
        decision = "correct_opt_in_stress_gain_not_mainline"
    elif stress["total_speedup"] >= 1.02:
        decision = "candidate_needs_accuracy_gate"
    else:
        decision = "experimental_scaffold_only"
    return {
        "timestamp": time.strftime("%F %T"),
        "implementation": {
            "env_enable": "PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1",
            "env_topk": "PHYTIUM_PRE_DFL_TOPK",
            "fallback_env_topk": "PHYTIUM_CANDIDATE_TOPK",
            "source": "src/ncnn/yolo_tail_decode.cpp",
        },
        "consistency": {
            "source": args.consistency,
            "images": csum.get("images"),
            "match_ratio": csum.get("match_ratio_vs_min_count"),
            "equal_count_image_ratio": csum.get("equal_count_image_ratio"),
            "mean_iou": csum.get("mean_iou"),
            "class_mismatch": csum.get("class_mismatch_candidates"),
            "score_mae": csum.get("score_mae"),
        },
        "comparisons": comparisons,
        "decision": decision,
        "recommendation": (
            "Keep pre-DFL top-k behind opt-in env flags. It is useful for dense-candidate stress cases "
            "and future batched DFL/VML experiments, but it should not replace the default route without COCO mAP and video E2E gains."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    c = report["consistency"]
    lines = [
        "# Pre-DFL Top-K Candidate Pruning Experiment",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Goal",
        "",
        "Test an opt-in native tail path that scans class logits first, keeps only the top-k anchors before DFL softmax/expectation, and then decodes boxes.",
        "",
        "This is part of the DFL / decode / sigmoid / top-k NEON-friendly route. Default behavior is unchanged unless both env gates are enabled.",
        "",
        "## Implementation",
        "",
        f"- Source: `{report['implementation']['source']}`",
        f"- Enable compact path: `{report['implementation']['env_enable']}`",
        f"- Top-k env: `{report['implementation']['env_topk']}`",
        f"- Compatibility alias: `{report['implementation']['fallback_env_topk']}`",
        "",
        "## Consistency Smoke",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| images | {c['images']} |",
        f"| match ratio | {float(c['match_ratio'] or 0.0):.4f} |",
        f"| equal-count image ratio | {float(c['equal_count_image_ratio'] or 0.0):.4f} |",
        f"| mean IoU | {float(c['mean_iou'] or 0.0):.6f} |",
        f"| score MAE | {float(c['score_mae'] or 0.0):.8f} |",
        f"| class mismatch | {c['class_mismatch']} |",
        "",
        "## Tensor E2E A/B",
        "",
        "| Case | Top-k | Conf | Candidates | Decode ms | Post ms | Total ms | Candidate reduction | Decode speedup | Post speedup | Total speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["comparisons"]:
        lines.append(
            f"| `{row['label']}` | `{row['topk']}` | {row['conf']:.4f} | "
            f"{row['baseline_candidates']:.2f} -> {row['candidate_candidates']:.2f} | "
            f"{row['baseline_decode_ms']:.6f} -> {row['candidate_decode_ms']:.6f} | "
            f"{row['baseline_post_ms']:.6f} -> {row['candidate_post_ms']:.6f} | "
            f"{row['baseline_total_ms']:.6f} -> {row['candidate_total_ms']:.6f} | "
            f"{row['candidate_reduction_pct']:.2f}% | "
            f"{row['decode_speedup']:.4f}x | {row['postprocess_speedup']:.4f}x | {row['total_speedup']:.4f}x |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- Decision: `{report['decision']}`.",
            f"- Recommendation: {report['recommendation']}",
            "",
            "Interpretation:",
            "",
            "- A wide top-k (`1000`) preserves outputs exactly in the current 100-frame smoke gate.",
            "- `topk=32` at `conf=0.01` barely prunes because this video remains sparse.",
            "- `topk=8` at `conf=0.001` reduces candidates strongly and improves the postprocess/decode slice, but whole tensor E2E is dominated by NCNN inference variance.",
            "- This branch should stay opt-in until it passes COCO accuracy and full video E2E gates on denser data.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(report, Path(args.md))
    print(f"pre-DFL top-k report json: {args.json}")
    print(f"pre-DFL top-k report md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

