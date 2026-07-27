from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize fixed-point preprocessing experiment")
    parser.add_argument("--reference", default="results/json/preprocess_breakdown_reuse_pad_img672.json")
    parser.add_argument("--fixedpoint", default="results/json/preprocess_fixedpoint_img672.json")
    parser.add_argument("--fixedpoint-reuse", default="results/json/preprocess_reuse_pad_fixedpoint_img672.json")
    parser.add_argument("--json", default="results/json/preprocess_fixedpoint_img672_summary.json")
    parser.add_argument("--md", default="docs/report/preprocess_fixedpoint_img672.md")
    return parser.parse_args()


def load(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    return json.loads(p.read_text(encoding="utf-8"))


def ms(data: dict[str, Any], section: str = "preprocess", key: str = "mean_ms") -> float:
    return float(data.get(section, {}).get(key, 0.0) or 0.0)


def diff(data: dict[str, Any], key: str) -> float:
    return float(data.get("diff_vs_current", {}).get(key, 0.0) or 0.0)


def speedup(base_ms: float, new_ms: float) -> float:
    return base_ms / new_ms if new_ms > 0 else 0.0


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    ref = load(args.reference)
    fp = load(args.fixedpoint)
    fp_reuse = load(args.fixedpoint_reuse)

    ref_ms = ms(ref)
    fp_ms = ms(fp)
    fp_reuse_ms = ms(fp_reuse)
    fp_speed = speedup(ref_ms, fp_ms)
    fp_reuse_speed = speedup(ref_ms, fp_reuse_ms)

    target_ms = 2.0
    best_candidate_ms = min(fp_ms, fp_reuse_ms) if fp_ms and fp_reuse_ms else 0.0
    best_candidate = "precompute_map_fixedpoint" if fp_ms <= fp_reuse_ms else "precompute_map_reuse_pad_fixedpoint"
    if fp_reuse_ms > ref_ms:
        decision = "reject_fixedpoint_q8_slower_than_float_reuse_pad"
    elif best_candidate_ms > target_ms:
        decision = "reject_fixedpoint_q8_misses_2ms_target"
    elif diff(fp_reuse, "max_abs") > 1e-3:
        decision = "reject_fixedpoint_q8_accuracy_drift"
    else:
        decision = "candidate_requires_video_gate"

    return {
        "timestamp": time.strftime("%F %T"),
        "sources": {
            "reference": args.reference,
            "fixedpoint": args.fixedpoint,
            "fixedpoint_reuse": args.fixedpoint_reuse,
        },
        "config": {
            "video": ref.get("video") or fp.get("video") or fp_reuse.get("video"),
            "width": ref.get("width") or fp.get("width") or fp_reuse.get("width"),
            "height": ref.get("height") or fp.get("height") or fp_reuse.get("height"),
            "input_size": ref.get("input_size") or fp.get("input_size") or fp_reuse.get("input_size"),
            "frames": ref.get("frames") or fp.get("frames") or fp_reuse.get("frames"),
        },
        "reference": {
            "variant": ref.get("variant"),
            "mean_ms": ref_ms,
            "p50_ms": ms(ref, key="p50_ms"),
            "p95_ms": ms(ref, key="p95_ms"),
            "max_abs_diff": diff(ref, "max_abs"),
            "mean_abs_diff": diff(ref, "mean_abs"),
        },
        "fixedpoint": {
            "variant": fp.get("variant"),
            "mean_ms": fp_ms,
            "p50_ms": ms(fp, key="p50_ms"),
            "p95_ms": ms(fp, key="p95_ms"),
            "speedup_vs_reference": fp_speed,
            "max_abs_diff": diff(fp, "max_abs"),
            "mean_abs_diff": diff(fp, "mean_abs"),
        },
        "fixedpoint_reuse": {
            "variant": fp_reuse.get("variant"),
            "mean_ms": fp_reuse_ms,
            "p50_ms": ms(fp_reuse, key="p50_ms"),
            "p95_ms": ms(fp_reuse, key="p95_ms"),
            "speedup_vs_reference": fp_reuse_speed,
            "max_abs_diff": diff(fp_reuse, "max_abs"),
            "mean_abs_diff": diff(fp_reuse, "mean_abs"),
        },
        "target": {
            "target_ms": target_ms,
            "best_candidate": best_candidate,
            "best_candidate_ms": best_candidate_ms,
            "gap_to_target_ms": max(0.0, best_candidate_ms - target_ms),
        },
        "decision": decision,
        "recommendation": (
            "Do not integrate scalar q8 fixed-point bilinear preprocessing into the video runner. "
            "It adds quantization drift and is slower than the exact float reuse-pad path. "
            "Continue with tile-local source access, row-pair cache, or a vendor VSIPL fused adapter."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    ref = report["reference"]
    fp = report["fixedpoint"]
    fp_reuse = report["fixedpoint_reuse"]
    target = report["target"]
    lines = [
        "# Fixed-Point Preprocessing Experiment",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Setup",
        "",
        f"- Video: `{cfg['video']}`",
        f"- Input frame: `{cfg['width']}x{cfg['height']}`",
        f"- Model input: `{cfg['input_size']}`",
        f"- Frames: `{cfg['frames']}`",
        "",
        "## Results",
        "",
        "| Variant | Mean ms | P50 ms | P95 ms | Speedup vs float reuse-pad | Max abs diff | Mean abs diff |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{ref['variant']}` | {ref['mean_ms']:.6f} | {ref['p50_ms']:.6f} | {ref['p95_ms']:.6f} | 1.0000x | {ref['max_abs_diff']:.8g} | {ref['mean_abs_diff']:.8g} |",
        f"| `{fp['variant']}` | {fp['mean_ms']:.6f} | {fp['p50_ms']:.6f} | {fp['p95_ms']:.6f} | {fp['speedup_vs_reference']:.4f}x | {fp['max_abs_diff']:.8g} | {fp['mean_abs_diff']:.8g} |",
        f"| `{fp_reuse['variant']}` | {fp_reuse['mean_ms']:.6f} | {fp_reuse['p50_ms']:.6f} | {fp_reuse['p95_ms']:.6f} | {fp_reuse['speedup_vs_reference']:.4f}x | {fp_reuse['max_abs_diff']:.8g} | {fp_reuse['mean_abs_diff']:.8g} |",
        "",
        "## Target Gap",
        "",
        f"- Target preprocess time: `{target['target_ms']:.2f} ms/frame`.",
        f"- Best fixed-point candidate: `{target['best_candidate']}` at `{target['best_candidate_ms']:.6f} ms/frame`.",
        f"- Gap to target: `{target['gap_to_target_ms']:.6f} ms/frame`.",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`.",
        f"- Recommendation: {report['recommendation']}",
        "",
        "Interpretation:",
        "",
        "- The q8 fixed-point path reduces some floating-point multiplies, but introduces integer conversion, rounding, and scalar arithmetic overhead.",
        "- The current exact float reuse-pad path remains faster and has near-zero tensor drift.",
        "- This is a useful negative result: fixed-point arithmetic alone is not the right path for the ROI bottleneck on this workload.",
        "- The next preprocessing attempt should attack memory/source access locality, not just arithmetic precision.",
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
    print(f"preprocess fixedpoint json: {args.json}")
    print(f"preprocess fixedpoint md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

