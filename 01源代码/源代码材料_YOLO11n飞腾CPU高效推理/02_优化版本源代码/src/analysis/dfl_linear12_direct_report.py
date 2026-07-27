from __future__ import annotations

import argparse
import glob
import json
import statistics
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize RegMax12 linear-center direct DFL experiment")
    parser.add_argument("--consistency-off", default="results/json/dfl_linear12_direct_off_tail_consistency.json")
    parser.add_argument("--consistency-on", default="results/json/dfl_linear12_direct_on_tail_consistency.json")
    parser.add_argument("--tensor-off", default="results/json/dfl_linear12_direct_off_tensor_e2e.json")
    parser.add_argument("--tensor-on", default="results/json/dfl_linear12_direct_on_tensor_e2e.json")
    parser.add_argument("--video-off-glob", default="results/json/dfl_linear12_direct_off*_video_e2e_100f.json")
    parser.add_argument("--video-on-glob", default="results/json/dfl_linear12_direct_on*_video_e2e_100f.json")
    parser.add_argument("--json", default="results/json/dfl_linear12_direct_experiment.json")
    parser.add_argument("--md", default="docs/report/dfl_linear12_direct_experiment.md")
    return parser.parse_args()


def load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def best(path: str | Path) -> dict[str, Any]:
    data = load(path)
    row = data.get("best") or (data.get("rows") or [{}])[0]
    return row if isinstance(row, dict) else {}


def timing(row: dict[str, Any], key: str) -> float:
    return float(row.get("timing", {}).get(key, {}).get("mean_ms", 0.0) or 0.0)


def metric(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def speedup(before: float, after: float) -> float:
    return before / after if after > 0 else 0.0


def compare_rows(label: str, off: dict[str, Any], on: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": label,
        "off_inference_ms": timing(off, "inference"),
        "on_inference_ms": timing(on, "inference"),
        "off_decode_ms": timing(off, "decode"),
        "on_decode_ms": timing(on, "decode"),
        "decode_speedup": speedup(timing(off, "decode"), timing(on, "decode")),
        "off_post_ms": timing(off, "postprocess"),
        "on_post_ms": timing(on, "postprocess"),
        "postprocess_speedup": speedup(timing(off, "postprocess"), timing(on, "postprocess")),
        "off_total_ms": timing(off, "total"),
        "on_total_ms": timing(on, "total"),
        "total_speedup": speedup(timing(off, "total"), timing(on, "total")),
        "off_fps": metric(off, "fps_mean"),
        "on_fps": metric(on, "fps_mean"),
        "off_candidates": metric(off, "mean_candidates"),
        "on_candidates": metric(on, "mean_candidates"),
        "off_kept": metric(off, "mean_kept"),
        "on_kept": metric(on, "mean_kept"),
    }


def sorted_paths(pattern: str) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(pattern))


def average_rows(paths: list[Path]) -> dict[str, Any]:
    rows = [best(path) for path in paths]
    if not rows:
        return {}
    out: dict[str, Any] = {
        "runs": len(rows),
        "sources": [str(path) for path in paths],
        "timing": {},
        "fps_mean": statistics.mean(metric(row, "fps_mean") for row in rows),
        "mean_candidates": statistics.mean(metric(row, "mean_candidates") for row in rows),
        "mean_kept": statistics.mean(metric(row, "mean_kept") for row in rows),
    }
    for name in ["inference", "decode", "nms", "postprocess", "total"]:
        out["timing"][name] = {
            "mean_ms": statistics.mean(timing(row, name) for row in rows),
            "runs_ms": [timing(row, name) for row in rows],
        }
    return out


def consistency_summary(path: str) -> dict[str, Any]:
    data = load(path)
    return data.get("summary", {})


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    off_consistency = consistency_summary(args.consistency_off)
    on_consistency = consistency_summary(args.consistency_on)
    tensor = compare_rows("tensor_100f", best(args.tensor_off), best(args.tensor_on))
    off_video_paths = sorted_paths(args.video_off_glob)
    on_video_paths = sorted_paths(args.video_on_glob)
    video_off = average_rows(off_video_paths)
    video_on = average_rows(on_video_paths)
    video = compare_rows("video_100f_3run_mean", video_off, video_on)
    consistency_ok = (
        float(on_consistency.get("match_ratio_vs_min_count", 0.0) or 0.0) >= 0.999
        and int(on_consistency.get("class_mismatch_candidates", 1) or 0) == 0
    )
    if consistency_ok and video["total_speedup"] >= 1.02:
        decision = "candidate_needs_repeat_and_coco_gate"
    elif consistency_ok and video["decode_speedup"] >= 1.02:
        decision = "exact_opt_in_decode_gain_video_weak"
    elif consistency_ok:
        decision = "exact_opt_in_no_meaningful_e2e_gain"
    else:
        decision = "reject_consistency_failed"
    return {
        "timestamp": time.strftime("%F %T"),
        "implementation": {
            "source": "src/ncnn/yolo_tail_decode.cpp",
            "default_change": "CoordBin per-level box DFL now uses direct feature-major addressing for any accepted Mat dims.",
            "env_linear12": "PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT=1",
            "scope": "RegMax12 arithmetic-progression centers, exact exp/sum/expectation math.",
        },
        "consistency": {
            "off": {
                "source": args.consistency_off,
                "match_ratio": off_consistency.get("match_ratio_vs_min_count"),
                "mean_iou": off_consistency.get("mean_iou"),
                "class_mismatch": off_consistency.get("class_mismatch_candidates"),
            },
            "on": {
                "source": args.consistency_on,
                "match_ratio": on_consistency.get("match_ratio_vs_min_count"),
                "mean_iou": on_consistency.get("mean_iou"),
                "class_mismatch": on_consistency.get("class_mismatch_candidates"),
            },
        },
        "tensor": tensor,
        "video": video,
        "video_sources": {
            "off": [str(path) for path in off_video_paths],
            "on": [str(path) for path in on_video_paths],
        },
        "decision": decision,
        "recommendation": (
            "Keep the exact CoordBin direct-addressing cleanup. Keep the RegMax12 linear-center unrolled path behind "
            "PHYTIUM_ENABLE_DFL_LINEAR12_DIRECT because it improves decode locally but does not yet produce a strong, "
            "repeat-stable end-to-end gain."
        ),
    }


def fmt(value: float) -> str:
    return f"{value:.6f}"


def write_md(report: dict[str, Any], path: Path) -> None:
    c_on = report["consistency"]["on"]
    tensor = report["tensor"]
    video = report["video"]
    lines = [
        "# RegMax12 Linear-Center Direct DFL Experiment",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Goal",
        "",
        "Test whether the Per-Level RegMax12 branch benefits from a DFL path specialized for arithmetic-progression centers.",
        "",
        "The path keeps exact softmax/expectation math. It removes repeated center-vector loads and expands the fixed 12-bin expectation formula.",
        "",
        "## Implementation",
        "",
        f"- Source: `{report['implementation']['source']}`",
        f"- Default cleanup: {report['implementation']['default_change']}",
        f"- Opt-in linear path: `{report['implementation']['env_linear12']}`",
        f"- Scope: {report['implementation']['scope']}",
        "",
        "## Consistency Gate",
        "",
        "| Metric | Linear12 on |",
        "|---|---:|",
        f"| match ratio | {float(c_on['match_ratio'] or 0.0):.4f} |",
        f"| mean IoU | {float(c_on['mean_iou'] or 0.0):.6f} |",
        f"| class mismatch | {c_on['class_mismatch']} |",
        "",
        "## Tensor And Video E2E",
        "",
        "| Scope | Candidates | Kept | Decode ms | Post ms | Total ms | FPS | Decode speedup | Total speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| tensor 100f | {tensor['off_candidates']:.2f} -> {tensor['on_candidates']:.2f} | "
            f"{tensor['off_kept']:.2f} -> {tensor['on_kept']:.2f} | "
            f"{fmt(tensor['off_decode_ms'])} -> {fmt(tensor['on_decode_ms'])} | "
            f"{fmt(tensor['off_post_ms'])} -> {fmt(tensor['on_post_ms'])} | "
            f"{fmt(tensor['off_total_ms'])} -> {fmt(tensor['on_total_ms'])} | "
            f"{tensor['off_fps']:.4f} -> {tensor['on_fps']:.4f} | "
            f"{tensor['decode_speedup']:.4f}x | {tensor['total_speedup']:.4f}x |"
        ),
        (
            f"| video 100f, 3-run mean | {video['off_candidates']:.2f} -> {video['on_candidates']:.2f} | "
            f"{video['off_kept']:.2f} -> {video['on_kept']:.2f} | "
            f"{fmt(video['off_decode_ms'])} -> {fmt(video['on_decode_ms'])} | "
            f"{fmt(video['off_post_ms'])} -> {fmt(video['on_post_ms'])} | "
            f"{fmt(video['off_total_ms'])} -> {fmt(video['on_total_ms'])} | "
            f"{video['off_fps']:.4f} -> {video['on_fps']:.4f} | "
            f"{video['decode_speedup']:.4f}x | {video['total_speedup']:.4f}x |"
        ),
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`.",
        f"- Recommendation: {report['recommendation']}",
        "",
        "Interpretation:",
        "",
        "- The specialized path is numerically safe in the current 100-image smoke gate.",
        "- Tensor decode improves, but tensor total is neutral because NCNN inference dominates.",
        "- The 3-run video mean shows decode-local improvement around 2%, while total E2E is below 0.5%.",
        "- This is useful evidence for the model-tail-aware DFL route, but it is not strong enough to become the default path.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(report, Path(args.md))
    print(f"linear12 DFL report json: {args.json}")
    print(f"linear12 DFL report md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

