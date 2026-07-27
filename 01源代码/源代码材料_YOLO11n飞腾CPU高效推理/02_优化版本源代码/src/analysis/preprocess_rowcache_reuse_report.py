from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize row-cache reuse preprocessing experiment")
    parser.add_argument("--reference", default="results/json/preprocess_rowcache_ref_reuse_pad_img672.json")
    parser.add_argument("--row-cache", default="results/json/preprocess_rowcache_reuse_pad_img672.json")
    parser.add_argument("--row-cache-neon", default="results/json/preprocess_rowcache_neon_reuse_pad_img672.json")
    parser.add_argument("--json", default="results/json/preprocess_rowcache_reuse_img672_summary.json")
    parser.add_argument("--md", default="docs/report/preprocess_rowcache_reuse_img672.md")
    return parser.parse_args()


def load(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    return json.loads(p.read_text(encoding="utf-8"))


def stat(data: dict[str, Any], key: str) -> float:
    return float(data.get("preprocess", {}).get(key, 0.0) or 0.0)


def diff(data: dict[str, Any], key: str) -> float:
    return float(data.get("diff_vs_current", {}).get(key, 0.0) or 0.0)


def row(data: dict[str, Any], ref_ms: float) -> dict[str, Any]:
    ms = stat(data, "mean_ms")
    return {
        "variant": data.get("variant"),
        "mean_ms": ms,
        "p50_ms": stat(data, "p50_ms"),
        "p95_ms": stat(data, "p95_ms"),
        "speedup_vs_reference": ref_ms / ms if ms > 0 else 0.0,
        "max_abs_diff": diff(data, "max_abs"),
        "mean_abs_diff": diff(data, "mean_abs"),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    ref_raw = load(args.reference)
    row_raw = load(args.row_cache)
    neon_raw = load(args.row_cache_neon)
    ref_ms = stat(ref_raw, "mean_ms")
    ref = row(ref_raw, ref_ms)
    row_cache = row(row_raw, ref_ms)
    row_cache_neon = row(neon_raw, ref_ms)
    best = min([row_cache, row_cache_neon], key=lambda item: item["mean_ms"])
    target_ms = 2.0
    if best["mean_ms"] > ref_ms:
        decision = "reject_row_cache_reuse_slower_than_precompute_map"
    elif best["mean_ms"] > target_ms:
        decision = "reject_row_cache_reuse_misses_2ms_target"
    else:
        decision = "candidate_requires_video_gate"
    return {
        "timestamp": time.strftime("%F %T"),
        "sources": {
            "reference": args.reference,
            "row_cache": args.row_cache,
            "row_cache_neon": args.row_cache_neon,
        },
        "config": {
            "video": ref_raw.get("video"),
            "width": ref_raw.get("width"),
            "height": ref_raw.get("height"),
            "input_size": ref_raw.get("input_size"),
            "frames": ref_raw.get("frames"),
        },
        "reference": ref,
        "row_cache": row_cache,
        "row_cache_neon": row_cache_neon,
        "target": {
            "target_ms": target_ms,
            "best_candidate": best["variant"],
            "best_candidate_ms": best["mean_ms"],
            "gap_to_reference_ms": best["mean_ms"] - ref_ms,
            "gap_to_target_ms": max(0.0, best["mean_ms"] - target_ms),
        },
        "decision": decision,
        "recommendation": (
            "Do not integrate row-cache reuse into the video runner. Scratch reuse removes allocation overhead, "
            "but the two-stage horizontal-cache plus vertical-store path still has more memory traffic than the direct "
            "precompute-map reuse-pad path. Continue with fixed-resolution direct ROI kernels, row-pair source reuse "
            "that avoids intermediate float rows, or a VSIPL-style fused preprocessing adapter."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    ref = report["reference"]
    row_cache = report["row_cache"]
    row_cache_neon = report["row_cache_neon"]
    target = report["target"]
    lines = [
        "# Row-Cache Reuse Preprocessing Experiment",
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
        "| Variant | Mean ms | P50 ms | P95 ms | Speedup vs precompute reuse-pad | Max abs diff | Mean abs diff |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{ref['variant']}` | {ref['mean_ms']:.6f} | {ref['p50_ms']:.6f} | {ref['p95_ms']:.6f} | 1.0000x | {ref['max_abs_diff']:.8g} | {ref['mean_abs_diff']:.8g} |",
        f"| `{row_cache['variant']}` | {row_cache['mean_ms']:.6f} | {row_cache['p50_ms']:.6f} | {row_cache['p95_ms']:.6f} | {row_cache['speedup_vs_reference']:.4f}x | {row_cache['max_abs_diff']:.8g} | {row_cache['mean_abs_diff']:.8g} |",
        f"| `{row_cache_neon['variant']}` | {row_cache_neon['mean_ms']:.6f} | {row_cache_neon['p50_ms']:.6f} | {row_cache_neon['p95_ms']:.6f} | {row_cache_neon['speedup_vs_reference']:.4f}x | {row_cache_neon['max_abs_diff']:.8g} | {row_cache_neon['mean_abs_diff']:.8g} |",
        "",
        "## Target Gap",
        "",
        f"- Target preprocess time: `{target['target_ms']:.2f} ms/frame`.",
        f"- Best row-cache candidate: `{target['best_candidate']}` at `{target['best_candidate_ms']:.6f} ms/frame`.",
        f"- Gap to reference: `{target['gap_to_reference_ms']:.6f} ms/frame`.",
        f"- Gap to target: `{target['gap_to_target_ms']:.6f} ms/frame`.",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`.",
        f"- Recommendation: {report['recommendation']}",
        "",
        "Interpretation:",
        "",
        "- Scratch-buffer reuse proves allocation was not the dominant cost.",
        "- NEON vertical blending helps the row-cache branch, but it still cannot beat direct precompute-map ROI writes.",
        "- The two-stage row-cache path writes and rereads six temporary float rows per output row, which adds memory traffic.",
        "- The next useful preprocessing attempt should keep direct ROI writes and improve source access locality without materializing intermediate float rows.",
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
    print(f"preprocess row-cache json: {args.json}")
    print(f"preprocess row-cache md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

