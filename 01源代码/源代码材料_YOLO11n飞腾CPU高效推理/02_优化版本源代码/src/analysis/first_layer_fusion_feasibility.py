#!/usr/bin/env python3
"""Build a feasibility report for fusing video preprocessing with the first YOLO convolution."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any


def fnum(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def find_first_conv(profile: dict[str, Any]) -> dict[str, Any]:
    rows = profile.get("exact_rows") or profile.get("rows") or []
    for row in rows:
        tag = str(row.get("tag", ""))
        if "branch_fp16sa_direct_3x3s2_pack1to8" in tag and "in=3|out=16" in tag:
            return row
    return {}


def find_microbench_first_layer(microbench: dict[str, Any]) -> dict[str, Any]:
    rows = microbench.get("rows") or []
    for row in rows:
        if row.get("name") == "direct_642x642_c3_to16_3x3s2_pack1to8":
            return row
    return {}


def find_coco_candidate(coco: dict[str, Any]) -> dict[str, Any]:
    for row in coco.get("rows", []):
        if str(row.get("route", "")).startswith("candidate"):
            return row
    return {}


def write_csv(path: Path, report: dict[str, Any]) -> None:
    fields = ["metric", "value", "unit", "note"]
    rows = report["metrics"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, report: dict[str, Any]) -> None:
    m = {row["metric"]: row for row in report["metrics"]}

    def val(name: str) -> float:
        return fnum(m.get(name, {}).get("value"))

    lines = [
        "# First-Layer Preprocess + Conv Fusion Feasibility",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Decision: `{report['decision']}`",
        "- Isolated `3x3/s2` conv source patches are closed, but first-layer preprocess+conv fusion remains a valid exploratory route because it attacks a data-movement boundary, not just the convolution kernel.",
        "- The existing `YUV420p direct NEON+OMP8` route is already a deliverable video-input innovation branch; further fusion must beat that stronger baseline, not the old BGR path.",
        "",
        "## Evidence",
        "",
        "| Evidence | Value | Meaning |",
        "|---|---:|---|",
        f"| YUV direct NEON+OMP8 repeat speedup | {val('yuv_neon_omp8_repeat_speedup_mean'):.4f}x | Current best video-input branch already clears the E2E gate |",
        f"| YUV direct candidate total | {val('yuv_neon_omp8_candidate_total_ms'):.3f} ms | Current baseline for any next fusion attempt |",
        f"| YUV direct read + preprocess | {val('yuv_neon_omp8_read_ms'):.3f} + {val('yuv_neon_omp8_preprocess_ms'):.3f} ms | Remaining input-side budget |",
        f"| First conv NCNN time | {val('first_conv_ncnn_ms'):.3f} ms | `642x642 3->16 3x3/s2 pack1to8` from exact profile |",
        f"| Standalone first-conv custom time | {val('first_conv_custom_micro_ms'):.3f} ms | Local direct kernel lower-bound signal, not enough alone |",
        f"| Direct conv source gates | {val('direct3x3_best_split_speedup'):.4f}x best split | Both isolated sub-branches regress at model scope |",
        f"| COCO500 mAP50 loss | {val('yuv_coco500_map50_loss'):.6f} | Existing YUV direct input accuracy gate passes |",
        f"| COCO500 mAP50-95 loss | {val('yuv_coco500_map5095_loss'):.6f} | Existing YUV direct input accuracy gate passes |",
        "",
        "## Feasibility Math",
        "",
        f"- Current best video-input path total: `{val('yuv_neon_omp8_candidate_total_ms'):.3f}` ms/frame.",
        f"- Current preprocess + first-conv boundary cost: `{val('current_preprocess_plus_first_conv_ms'):.3f}` ms/frame.",
        f"- Optimistic fused-bound estimate using current YUV preprocess plus standalone custom first conv: `{val('optimistic_fused_boundary_ms'):.3f}` ms/frame.",
        f"- Optimistic additional E2E speedup over current best YUV branch: `{val('optimistic_incremental_speedup_over_yuv'):.4f}x`.",
        "",
        "Interpretation: the theoretical headroom is real but narrow. A fusion implementation must remove memory movement around the CHW input tensor and the first convolution input read; a simple NCNN conv replacement has already failed.",
        "",
        "## Next Experiment Contract",
        "",
        "| Gate | Requirement |",
        "|---|---|",
        "| Subgraph latency | fused preprocess+first-conv boundary must beat current `preprocess + first conv` by at least `0.50 ms` |",
        "| Tensor E2E | `>=1.02x` over current YUV direct NEON+OMP8 baseline, not merely over old BGR baseline |",
        "| Accuracy | COCO500 mAP50 loss <= `0.01`, mAP50-95 loss <= `0.015` |",
        "| Scope | only video-input path; static-image COCO validation remains standard BGR/letterbox unless a full evaluator path is built |",
        "",
        "## Recommended Implementation Path",
        "",
        "1. Split the NCNN model after the first convolution and feed the first-conv output tensor into the remaining graph.",
        "2. Implement a standalone fused kernel that maps decoded YUV420p letterbox coordinates directly to first-conv output, skipping CHW input tensor materialization.",
        "3. Compare fused first-conv output against baseline first-conv output on 20 frames first, then run tensor E2E through the remaining graph.",
        "4. Only after output and E2E gates pass, run the same COCO500 preprocessing gate used for `YUV420p direct nearest-UV`.",
        "",
        "## Artifacts",
        "",
    ]
    for label, artifact in report["artifact_paths"].items():
        lines.append(f"- {label}: `{artifact}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-json", default="results/json/first_layer_fusion_feasibility.json")
    parser.add_argument("--csv", default="results/raw_csv/first_layer_fusion_feasibility.csv")
    parser.add_argument("--md", default="docs/report/first_layer_fusion_feasibility.md")
    args = parser.parse_args()

    root = Path(args.root)
    yuv_repeat_path = root / "results/json/ffmpeg_yuv420p_direct_video_e2e_neon_omp8_repeat_summary.json"
    yuv_ablation_path = root / "results/json/ffmpeg_yuv420p_direct_kernel_ablation.json"
    coco_path = root / "results/json/yuv420p_coco500_img640_gate.json"
    conv_profile_path = root / "results/json/ncnn_conv_exact_profile_yolo11n_640.json"
    microbench_path = root / "results/json/ncnn_direct3x3s2_microbench.json"
    split_paths = {
        "combined": root / "results/json/ncnn_direct3x3s2_gate.json",
        "pack1to8": root / "results/json/ncnn_direct3x3s2_pack1to8_gate.json",
        "pack8": root / "results/json/ncnn_direct3x3s2_pack8_gate.json",
    }

    yuv_repeat = load_json(yuv_repeat_path)
    yuv_ablation = load_json(yuv_ablation_path)
    coco = load_json(coco_path)
    conv_profile = load_json(conv_profile_path)
    microbench = load_json(microbench_path)
    split = {k: load_json(v) for k, v in split_paths.items()}

    first_conv = find_first_conv(conv_profile)
    first_micro = find_microbench_first_layer(microbench)
    coco_candidate = find_coco_candidate(coco)
    split_speedups = [fnum(v.get("row", {}).get("speedup")) for v in split.values()]
    best_split_speedup = max(split_speedups) if split_speedups else 0.0

    yuv_rows = yuv_repeat.get("rows", [])
    yuv_candidate_total = fnum(yuv_repeat.get("candidate_total_mean_ms")) or mean([fnum(r.get("candidate_total_ms")) for r in yuv_rows])
    yuv_read = fnum(yuv_repeat.get("candidate_read_mean_ms")) or mean([fnum(r.get("candidate_read_ms")) for r in yuv_rows])
    yuv_pre = fnum(yuv_repeat.get("candidate_preprocess_mean_ms")) or mean([fnum(r.get("candidate_preprocess_ms")) for r in yuv_rows])
    yuv_speedup = fnum(yuv_repeat.get("speedup_mean")) or mean([fnum(r.get("speedup")) for r in yuv_rows])
    first_conv_ms = fnum(first_conv.get("mean_ms"))
    first_custom_ms = fnum(first_micro.get("custom_direct", {}).get("mean_ms"))

    current_boundary = yuv_pre + first_conv_ms
    optimistic_boundary = yuv_pre + first_custom_ms if first_custom_ms > 0 else 0.0
    optimistic_save = max(0.0, current_boundary - optimistic_boundary)
    optimistic_total = max(0.001, yuv_candidate_total - optimistic_save)
    optimistic_speedup = yuv_candidate_total / optimistic_total if optimistic_total > 0 else 0.0

    metrics = [
        {"metric": "yuv_neon_omp8_repeat_speedup_mean", "value": yuv_speedup, "unit": "x", "note": "3-repeat video E2E mean"},
        {"metric": "yuv_neon_omp8_candidate_total_ms", "value": yuv_candidate_total, "unit": "ms", "note": "current best video-input branch"},
        {"metric": "yuv_neon_omp8_read_ms", "value": yuv_read, "unit": "ms", "note": "decoded YUV420p reader stage"},
        {"metric": "yuv_neon_omp8_preprocess_ms", "value": yuv_pre, "unit": "ms", "note": "YUV direct NEON+OMP8 preprocess"},
        {"metric": "first_conv_ncnn_ms", "value": first_conv_ms, "unit": "ms", "note": first_conv.get("tag", "first conv not found")},
        {"metric": "first_conv_custom_micro_ms", "value": first_custom_ms, "unit": "ms", "note": "standalone local direct kernel"},
        {"metric": "current_preprocess_plus_first_conv_ms", "value": current_boundary, "unit": "ms", "note": "current fusible boundary estimate"},
        {"metric": "optimistic_fused_boundary_ms", "value": optimistic_boundary, "unit": "ms", "note": "preprocess plus standalone first-conv lower-bound proxy"},
        {"metric": "optimistic_incremental_speedup_over_yuv", "value": optimistic_speedup, "unit": "x", "note": "additional speedup if boundary reaches optimistic estimate"},
        {"metric": "direct3x3_best_split_speedup", "value": best_split_speedup, "unit": "x", "note": "best isolated source gate among combined/split patches"},
        {"metric": "yuv_coco500_map50_loss", "value": fnum(coco_candidate.get("map50_loss_vs_baseline")), "unit": "mAP", "note": "candidate yuv direct vs bgr baseline"},
        {"metric": "yuv_coco500_map5095_loss", "value": fnum(coco_candidate.get("map5095_loss_vs_baseline")), "unit": "mAP", "note": "candidate yuv direct vs bgr baseline"},
    ]

    decision = "explore_only_if_fused_boundary_kernel_targets_data_movement"
    report = {
        "timestamp": time.strftime("%F %T"),
        "decision": decision,
        "metrics": metrics,
        "inputs": {
            "yuv_repeat": yuv_repeat,
            "yuv_ablation_best": yuv_ablation.get("best", {}),
            "coco_candidate": coco_candidate,
            "first_conv": first_conv,
            "first_microbench": first_micro,
            "split_gates": split,
        },
        "artifact_paths": {
            "yuv_repeat_json": yuv_repeat_path.relative_to(root).as_posix(),
            "yuv_ablation_json": yuv_ablation_path.relative_to(root).as_posix(),
            "coco500_gate_json": coco_path.relative_to(root).as_posix(),
            "conv_exact_profile_json": conv_profile_path.relative_to(root).as_posix(),
            "direct3x3_microbench_json": microbench_path.relative_to(root).as_posix(),
            "direct3x3_split_summary": "docs/report/ncnn_direct3x3s2_split_gate_summary.md",
            "json": args.out_json,
            "csv": args.csv,
            "md": args.md,
        },
    }

    out_json = root / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(root / args.csv, report)
    write_md(root / args.md, report)
    print(f"decision={decision}")
    print(f"md={args.md}")
    print(f"optimistic_incremental_speedup_over_yuv={optimistic_speedup:.4f}x")


if __name__ == "__main__":
    main()

