from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize preprocessing pad/ROI breakdown")
    parser.add_argument("--precompute", default="results/json/preprocess_breakdown_precompute_map_img672.json")
    parser.add_argument("--reuse", default="results/json/preprocess_breakdown_reuse_pad_img672.json")
    parser.add_argument("--json", default="results/json/preprocess_breakdown_img672.json")
    parser.add_argument("--md", default="docs/report/preprocess_breakdown_img672.md")
    return parser.parse_args()


def load(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def stat(data: dict[str, Any], section: str, key: str = "mean_ms") -> float:
    return float(data.get(section, {}).get(key, 0.0) or 0.0)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    pre = load(args.precompute)
    reuse = load(args.reuse)
    pre_total = stat(pre, "preprocess")
    pre_pad = stat(pre, "pad_fill")
    pre_roi = stat(pre, "roi_write")
    reuse_total = stat(reuse, "preprocess")
    reuse_roi = stat(reuse, "roi_write")
    roi_share = pre_roi / pre_total if pre_total > 0 else 0.0
    pad_share = pre_pad / pre_total if pre_total > 0 else 0.0
    reuse_speedup = pre_total / reuse_total if reuse_total > 0 else 0.0
    target = 2.0
    needed_roi_gain = reuse_roi - target
    needed_roi_pct = needed_roi_gain / reuse_roi if reuse_roi > 0 else 0.0
    if reuse_roi <= target:
        decision = "target_already_met"
    elif roi_share >= 0.85:
        decision = "roi_write_is_bottleneck"
    else:
        decision = "mixed_pad_and_roi_bottleneck"
    return {
        "timestamp": time.strftime("%F %T"),
        "sources": {
            "precompute": args.precompute,
            "reuse": args.reuse,
        },
        "config": {
            "video": pre.get("video") or reuse.get("video"),
            "width": pre.get("width") or reuse.get("width"),
            "height": pre.get("height") or reuse.get("height"),
            "input_size": pre.get("input_size") or reuse.get("input_size"),
            "frames": pre.get("frames") or reuse.get("frames"),
        },
        "precompute_map": {
            "total_ms": pre_total,
            "pad_fill_ms": pre_pad,
            "roi_write_ms": pre_roi,
            "pad_share": pad_share,
            "roi_share": roi_share,
            "diff_max_abs": pre.get("diff_vs_current", {}).get("max_abs"),
        },
        "reuse_pad": {
            "total_ms": reuse_total,
            "pad_fill_ms": stat(reuse, "pad_fill"),
            "roi_write_ms": reuse_roi,
            "speedup_vs_precompute": reuse_speedup,
            "diff_max_abs": reuse.get("diff_vs_current", {}).get("max_abs"),
        },
        "target_analysis": {
            "target_ms": target,
            "needed_roi_gain_ms": max(0.0, needed_roi_gain),
            "needed_roi_reduction_pct": max(0.0, needed_roi_pct * 100.0),
        },
        "decision": decision,
        "recommendation": (
            "Do not spend more effort on pad-fill reuse alone. The next NEON preprocessing experiment should target "
            "ROI bilinear/write directly with fixed-resolution or tile-local source access, or use a VSIPL-backed fused wrapper."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    pre = report["precompute_map"]
    reuse = report["reuse_pad"]
    target = report["target_analysis"]
    lines = [
        "# Preprocessing Breakdown: Pad Fill vs ROI Write",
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
        "| Variant | Total ms | Pad fill ms | ROI write ms | Pad share | ROI share | Max abs diff |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `precompute_map_breakdown` | {pre['total_ms']:.6f} | {pre['pad_fill_ms']:.6f} | {pre['roi_write_ms']:.6f} | {pre['pad_share']*100:.2f}% | {pre['roi_share']*100:.2f}% | {pre['diff_max_abs']} |",
        f"| `precompute_map_reuse_pad_breakdown` | {reuse['total_ms']:.6f} | {reuse['pad_fill_ms']:.6f} | {reuse['roi_write_ms']:.6f} | 0.00% | 100.00% | {reuse['diff_max_abs']} |",
        "",
        "## Target Gap",
        "",
        f"- Target preprocess time: `{target['target_ms']:.2f} ms/frame`.",
        f"- Current reuse-pad ROI path: `{reuse['roi_write_ms']:.6f} ms/frame`.",
        f"- Required ROI reduction to hit target: `{target['needed_roi_gain_ms']:.6f} ms` (`{target['needed_roi_reduction_pct']:.2f}%`).",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`.",
        f"- Recommendation: {report['recommendation']}",
        "",
        "Interpretation:",
        "",
        "- Pad fill is small compared with ROI bilinear/write. Reusing the padded tensor is still good hygiene, but it is not enough to reach 2 ms/frame.",
        "- The failed full-ROI NEON v2 path expanded too much per-pixel metadata and paid scalar lane-gather costs.",
        "- The next useful kernel should reduce ROI write cost directly: fixed 1280x720 -> 672/640 mapping, tile-local source access, or fixed-point bilinear weights.",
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
    print(f"preprocess breakdown json: {args.json}")
    print(f"preprocess breakdown md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()


