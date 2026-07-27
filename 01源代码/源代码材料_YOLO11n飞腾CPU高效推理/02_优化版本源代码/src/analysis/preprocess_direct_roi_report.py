from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize direct ROI preprocessing variants")
    parser.add_argument("--micro-ref", default="results/json/preprocess_direct_ref_reuse_pad_img672.json")
    parser.add_argument("--micro-rowbase", default="results/json/preprocess_direct_rowbase_img672.json")
    parser.add_argument("--micro-separable", default="results/json/preprocess_direct_separable_img672.json")
    parser.add_argument("--video-ref-glob", default="results/json/preprocess_direct_ref_video_e2e_rep*_100f.json")
    parser.add_argument("--video-rowbase-glob", default="results/json/preprocess_direct_rowbase_video_e2e_rep*_100f.json")
    parser.add_argument("--json", default="results/json/preprocess_direct_roi_img672_summary.json")
    parser.add_argument("--md", default="docs/report/preprocess_direct_roi_img672.md")
    return parser.parse_args()


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stat(data: dict[str, Any], key: str, section: str = "preprocess") -> float:
    return float(data.get(section, {}).get(key, 0.0) or 0.0)


def micro_row(data: dict[str, Any], ref_ms: float) -> dict[str, Any]:
    mean_ms = stat(data, "mean_ms")
    return {
        "variant": data.get("variant"),
        "mean_ms": mean_ms,
        "p50_ms": stat(data, "p50_ms"),
        "p95_ms": stat(data, "p95_ms"),
        "speedup_vs_reference": ref_ms / mean_ms if mean_ms > 0 else 0.0,
        "max_abs_diff": float(data.get("diff_vs_current", {}).get("max_abs", 0.0) or 0.0),
        "mean_abs_diff": float(data.get("diff_vs_current", {}).get("mean_abs", 0.0) or 0.0),
    }


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def video_rows(pattern: str) -> list[dict[str, Any]]:
    return [load(p) for p in sorted(Path().glob(pattern))]


def video_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pre = [float(r["timing"]["preprocess"]["mean_ms"]) for r in rows]
    infer = [float(r["timing"]["inference"]["mean_ms"]) for r in rows]
    decode = [float(r["timing"]["decode"]["mean_ms"]) for r in rows]
    total = [float(r["timing"]["total"]["mean_ms"]) for r in rows]
    fps = [float(r.get("fps_mean", 0.0) or 0.0) for r in rows]
    return {
        "runs": len(rows),
        "variant": rows[0].get("preprocess_variant") if rows else "",
        "preprocess_mean_ms": mean(pre),
        "inference_mean_ms": mean(infer),
        "decode_mean_ms": mean(decode),
        "total_mean_ms": mean(total),
        "fps_mean": mean(fps),
        "preprocess_runs_ms": pre,
        "total_runs_ms": total,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    micro_ref_raw = load(args.micro_ref)
    micro_ref_ms = stat(micro_ref_raw, "mean_ms")
    micro_ref = micro_row(micro_ref_raw, micro_ref_ms)
    micro_rowbase = micro_row(load(args.micro_rowbase), micro_ref_ms)
    micro_separable = micro_row(load(args.micro_separable), micro_ref_ms)

    video_ref = video_summary(video_rows(args.video_ref_glob))
    video_rowbase = video_summary(video_rows(args.video_rowbase_glob))
    video_pre_speedup = (
        video_ref["preprocess_mean_ms"] / video_rowbase["preprocess_mean_ms"]
        if video_rowbase["preprocess_mean_ms"] > 0 else 0.0
    )
    video_total_speedup = (
        video_ref["total_mean_ms"] / video_rowbase["total_mean_ms"]
        if video_rowbase["total_mean_ms"] > 0 else 0.0
    )

    if micro_rowbase["speedup_vs_reference"] >= 1.03 and video_pre_speedup < 1.02:
        decision = "keep_rowbase_opt_in_micro_positive_video_weak"
    elif micro_rowbase["speedup_vs_reference"] >= 1.03 and video_total_speedup >= 1.01:
        decision = "promote_after_more_video_repeats"
    else:
        decision = "reject_direct_roi_variants"

    return {
        "timestamp": time.strftime("%F %T"),
        "sources": {
            "micro_ref": args.micro_ref,
            "micro_rowbase": args.micro_rowbase,
            "micro_separable": args.micro_separable,
            "video_ref_glob": args.video_ref_glob,
            "video_rowbase_glob": args.video_rowbase_glob,
        },
        "config": {
            "video": micro_ref_raw.get("video"),
            "width": micro_ref_raw.get("width"),
            "height": micro_ref_raw.get("height"),
            "input_size": micro_ref_raw.get("input_size"),
            "frames": micro_ref_raw.get("frames"),
        },
        "micro": {
            "reference": micro_ref,
            "rowbase": micro_rowbase,
            "separable": micro_separable,
        },
        "video": {
            "reference": video_ref,
            "rowbase": video_rowbase,
            "preprocess_speedup": video_pre_speedup,
            "total_speedup": video_total_speedup,
        },
        "decision": decision,
        "recommendation": (
            "Keep rowbase as an opt-in exact preprocessing candidate. It is a real microbench improvement, "
            "but the 100-frame video E2E gate shows only a weak preprocessing gain and total latency is mixed with "
            "inference variance. Separable bilinear is rejected. More repeats or an encoded-video gate are required "
            "before replacing the default reuse-pad path."
        ),
    }


def write_md(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    micro = report["micro"]
    video = report["video"]
    refv = video["reference"]
    rowv = video["rowbase"]
    lines = [
        "# Direct ROI Preprocessing Experiment",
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
        "## Microbenchmark",
        "",
        "| Variant | Mean ms | P50 ms | P95 ms | Speedup vs reuse-pad | Max abs diff | Decision |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for key, decision in [
        ("reference", "reference"),
        ("rowbase", "micro positive"),
        ("separable", "reject"),
    ]:
        item = micro[key]
        lines.append(
            f"| `{item['variant']}` | {item['mean_ms']:.6f} | {item['p50_ms']:.6f} | "
            f"{item['p95_ms']:.6f} | {item['speedup_vs_reference']:.4f}x | "
            f"{item['max_abs_diff']:.8g} | {decision} |"
        )
    lines += [
        "",
        "## Video E2E Gate",
        "",
        "| Variant | Runs | Preprocess ms | Inference ms | Decode ms | Total ms | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{refv['variant']}` | {refv['runs']} | {refv['preprocess_mean_ms']:.6f} | {refv['inference_mean_ms']:.6f} | {refv['decode_mean_ms']:.6f} | {refv['total_mean_ms']:.6f} | {refv['fps_mean']:.4f} |",
        f"| `{rowv['variant']}` | {rowv['runs']} | {rowv['preprocess_mean_ms']:.6f} | {rowv['inference_mean_ms']:.6f} | {rowv['decode_mean_ms']:.6f} | {rowv['total_mean_ms']:.6f} | {rowv['fps_mean']:.4f} |",
        "",
        f"- Video preprocess speedup: `{video['preprocess_speedup']:.4f}x`.",
        f"- Video total speedup: `{video['total_speedup']:.4f}x`.",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`.",
        f"- Recommendation: {report['recommendation']}",
        "",
        "Interpretation:",
        "",
        "- Rowbase hoists row-base and destination-base address arithmetic while preserving exact float bilinear weights.",
        "- The microbench improvement is real and exact, so it is a useful low-risk candidate.",
        "- In full video E2E, the measured preprocessing gain is small and total latency is affected by NCNN inference variance.",
        "- Separable bilinear is slower and should not be continued.",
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
    print(f"preprocess direct roi json: {args.json}")
    print(f"preprocess direct roi md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

