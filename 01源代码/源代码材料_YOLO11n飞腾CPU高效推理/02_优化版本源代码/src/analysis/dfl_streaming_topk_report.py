from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize streaming pre-DFL top-k experiments")
    parser.add_argument("--consistency", default="results/json/dfl_streaming_topk1000_tail_consistency.json")
    parser.add_argument("--topk32-off", default="results/json/dfl_streaming_topk32_off_conf001_tensor_e2e.json")
    parser.add_argument("--topk32-on", default="results/json/dfl_streaming_topk32_on_conf001_tensor_e2e.json")
    parser.add_argument("--topk8-off", default="results/json/dfl_streaming_topk8_off_conf0001_tensor_e2e.json")
    parser.add_argument("--topk8-on", default="results/json/dfl_streaming_topk8_on_conf0001_tensor_e2e.json")
    parser.add_argument("--video-topk8-off", default="results/json/dfl_streaming_topk8_off_conf0001_video_e2e_100f.json")
    parser.add_argument("--video-topk8-on", default="results/json/dfl_streaming_topk8_on_conf0001_video_e2e_100f.json")
    parser.add_argument("--json", default="results/json/dfl_streaming_topk_experiment.json")
    parser.add_argument("--md", default="docs/report/dfl_streaming_topk_experiment.md")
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


def metric(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def speedup(before: float, after: float) -> float:
    return before / after if after > 0 else 0.0


def compare(label: str, off: dict[str, Any], on: dict[str, Any], scope: str) -> dict[str, Any]:
    return {
        "label": label,
        "scope": scope,
        "conf": metric(on, "conf"),
        "off_decode_ms": metric(off, "decode_mean_ms"),
        "on_decode_ms": metric(on, "decode_mean_ms"),
        "decode_speedup": speedup(metric(off, "decode_mean_ms"), metric(on, "decode_mean_ms")),
        "off_post_ms": metric(off, "postprocess_mean_ms"),
        "on_post_ms": metric(on, "postprocess_mean_ms"),
        "postprocess_speedup": speedup(metric(off, "postprocess_mean_ms"), metric(on, "postprocess_mean_ms")),
        "off_total_ms": metric(off, "total_mean_ms"),
        "on_total_ms": metric(on, "total_mean_ms"),
        "total_speedup": speedup(metric(off, "total_mean_ms"), metric(on, "total_mean_ms")),
        "off_fps": metric(off, "fps_mean"),
        "on_fps": metric(on, "fps_mean"),
        "off_candidates": metric(off, "mean_candidates"),
        "on_candidates": metric(on, "mean_candidates"),
        "off_kept": metric(off, "mean_kept"),
        "on_kept": metric(on, "mean_kept"),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    consistency = load(args.consistency)
    csum = consistency.get("summary", {})
    comparisons = [
        compare("tensor_topk32_conf001", best(args.topk32_off), best(args.topk32_on), "tensor"),
        compare("tensor_topk8_conf0001", best(args.topk8_off), best(args.topk8_on), "tensor"),
        compare("video_topk8_conf0001_100f", best(args.video_topk8_off), best(args.video_topk8_on), "video"),
    ]
    class_mismatch = int(csum.get("class_mismatch_candidates", 1) or 0)
    consistency_ok = (
        float(csum.get("match_ratio_vs_min_count", 0.0) or 0.0) >= 0.999
        and float(csum.get("equal_count_image_ratio", 0.0) or 0.0) >= 0.999
        and class_mismatch == 0
    )
    best_total_speedup = max((row["total_speedup"] for row in comparisons), default=0.0)
    best_decode_speedup = max((row["decode_speedup"] for row in comparisons), default=0.0)
    if consistency_ok and best_total_speedup >= 1.02:
        decision = "candidate_needs_coco_and_repeat_video_gate"
    elif consistency_ok and best_decode_speedup > 1.0:
        decision = "correct_opt_in_weak_gain_not_mainline"
    elif consistency_ok:
        decision = "correct_scaffold_no_speed_gain"
    else:
        decision = "reject_consistency_failed"
    return {
        "timestamp": time.strftime("%F %T"),
        "implementation": {
            "source": "src/ncnn/yolo_tail_decode.cpp",
            "env_compact": "PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1",
            "env_topk": "PHYTIUM_PRE_DFL_TOPK",
            "env_streaming": "PHYTIUM_ENABLE_STREAMING_PRE_DFL_TOPK=1",
        },
        "consistency": {
            "source": args.consistency,
            "images": csum.get("images"),
            "match_ratio": csum.get("match_ratio_vs_min_count"),
            "equal_count_image_ratio": csum.get("equal_count_image_ratio"),
            "mean_iou": csum.get("mean_iou"),
            "score_mae": csum.get("score_mae"),
            "class_mismatch": csum.get("class_mismatch_candidates"),
        },
        "comparisons": comparisons,
        "decision": decision,
        "recommendation": (
            "Keep streaming pre-DFL top-k as an opt-in engineering scaffold. It proves that top-k can be folded into "
            "the class-scan phase without changing wide-topk outputs, but the measured tensor/video E2E gain is too "
            "small for default promotion."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    c = report["consistency"]
    lines = [
        "# Streaming Pre-DFL Top-K Experiment",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Goal",
        "",
        "Fold pre-DFL top-k maintenance into the class-logit scan instead of collecting all candidate anchors and pruning with `nth_element` afterwards.",
        "",
        "This is an opt-in step toward a fused DFL/decode/sigmoid/top-k native tail kernel for the Per-Level RegMax branch. Default behavior is unchanged.",
        "",
        "## Implementation",
        "",
        f"- Source: `{report['implementation']['source']}`",
        f"- Compact DFL gate: `{report['implementation']['env_compact']}`",
        f"- Top-k env: `{report['implementation']['env_topk']}`",
        f"- Streaming gate: `{report['implementation']['env_streaming']}`",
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
        "## Off vs Streaming On",
        "",
        "| Case | Scope | Conf | Candidates | Kept | Decode ms | Post ms | Total ms | FPS | Decode speedup | Total speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["comparisons"]:
        lines.append(
            f"| `{row['label']}` | {row['scope']} | {row['conf']:.4f} | "
            f"{row['off_candidates']:.2f} -> {row['on_candidates']:.2f} | "
            f"{row['off_kept']:.2f} -> {row['on_kept']:.2f} | "
            f"{row['off_decode_ms']:.6f} -> {row['on_decode_ms']:.6f} | "
            f"{row['off_post_ms']:.6f} -> {row['on_post_ms']:.6f} | "
            f"{row['off_total_ms']:.6f} -> {row['on_total_ms']:.6f} | "
            f"{row['off_fps']:.4f} -> {row['on_fps']:.4f} | "
            f"{row['decode_speedup']:.4f}x | {row['total_speedup']:.4f}x |"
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
            "- Wide `topk=1000` preserves output counts and classes, so the streaming candidate maintenance logic is correct for the smoke gate.",
            "- `topk=32` and `topk=8` show only tiny decode/postprocess improvements versus the old collect-then-prune path.",
            "- The 100-frame video stress gate improves by only about 0.1%, which is far below a default-promotion threshold.",
            "- This remains useful as a scaffold for future batched DFL/VML work, where reducing materialized candidates before math-library calls may matter more.",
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
    print(f"streaming top-k report json: {args.json}")
    print(f"streaming top-k report md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

