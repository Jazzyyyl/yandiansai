from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine deep innovation experiment reports")
    parser.add_argument("--profile-json", default="results/json/ncnn_param_profile_yolo11n.json")
    parser.add_argument("--nms-json", default="results/json/nms_real_bench.json")
    parser.add_argument("--candidate-json", default="results/json/real_nms_candidates.json")
    parser.add_argument("--runtime-json", default="results/json/ncnn_runtime_options_yolo11n.json")
    parser.add_argument("--runtime-real-json", default="results/json/ncnn_runtime_options_yolo11n_real_tensors.json")
    parser.add_argument("--runtime-video-json", default="results/json/ncnn_runtime_options_yolo11n_video_tensors.json")
    parser.add_argument("--md", default="docs/report/core_innovation_summary.md")
    return parser.parse_args()


def maybe_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    profile = maybe_json(args.profile_json)
    nms = maybe_json(args.nms_json)
    cand = maybe_json(args.candidate_json)
    runtime = maybe_json(args.runtime_json)
    runtime_real = maybe_json(args.runtime_real_json)
    runtime_video = maybe_json(args.runtime_video_json)
    op_counts = profile.get("op_counts", {})
    total_gmacs = float(profile.get("total_estimated_gmacs", 0.0) or 0.0)
    speedup = float(nms.get("speedup", 0.0) or 0.0)
    nms_gate = speedup >= 1.2 and int(nms.get("mismatch_samples", 1) or 1) == 0
    runtime_best = runtime.get("best", {}) if runtime else {}
    runtime_rows = runtime.get("rows", []) if runtime else []
    false_rows = [r for r in runtime_rows if str(r.get("packing")).lower() == "false"]
    true_rows = [r for r in runtime_rows if str(r.get("packing")).lower() == "true"]
    best_false = min(false_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if false_rows else {}
    best_true = min(true_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if true_rows else {}
    layout_speedup = (
        float(best_false.get("mean_ms", 0.0)) / float(best_true.get("mean_ms", 1e18))
        if best_false and best_true and float(best_true.get("mean_ms", 0.0)) > 0
        else 0.0
    )
    runtime_gate = layout_speedup >= 1.10
    real_best = runtime_real.get("best", {}) if runtime_real else {}
    real_rows = runtime_real.get("rows", []) if runtime_real else []
    real_false_rows = [r for r in real_rows if str(r.get("packing")).lower() == "false"]
    real_true_rows = [r for r in real_rows if str(r.get("packing")).lower() == "true"]
    real_best_false = min(real_false_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if real_false_rows else {}
    real_best_true = min(real_true_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if real_true_rows else {}
    real_layout_speedup = (
        float(real_best_false.get("mean_ms", 0.0)) / float(real_best_true.get("mean_ms", 1e18))
        if real_best_false and real_best_true and float(real_best_true.get("mean_ms", 0.0)) > 0
        else 0.0
    )
    real_runtime_gate = real_layout_speedup >= 1.10
    video_best = runtime_video.get("best", {}) if runtime_video else {}
    video_rows = runtime_video.get("rows", []) if runtime_video else []
    video_false_rows = [r for r in video_rows if str(r.get("packing")).lower() == "false"]
    video_true_rows = [r for r in video_rows if str(r.get("packing")).lower() == "true"]
    video_best_false = min(video_false_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if video_false_rows else {}
    video_best_true = min(video_true_rows, key=lambda r: float(r.get("mean_ms", 1e18))) if video_true_rows else {}
    video_layout_speedup = (
        float(video_best_false.get("mean_ms", 0.0)) / float(video_best_true.get("mean_ms", 1e18))
        if video_best_false and video_best_true and float(video_best_true.get("mean_ms", 0.0)) > 0
        else 0.0
    )
    video_runtime_gate = video_layout_speedup >= 1.10
    lines = [
        "# Core Innovation Summary",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Current Technical Hypothesis",
        "",
        "- The existing backend migration is not enough to claim a core innovation.",
        "- The stronger technical route is a Phytium-aware detection-head/postprocess optimization stack.",
        "- First-round evidence should decide whether NMS/NEON is worth integrating into E2E, or whether the bottleneck is native NCNN wrapper/model execution.",
        "",
        "## Evidence Snapshot",
        "",
        f"- NCNN graph operators: Convolution={op_counts.get('Convolution', '-')}, Swish={op_counts.get('Swish', '-')}, "
        f"DepthWise={op_counts.get('ConvolutionDepthWise', '-')}, MatMul={op_counts.get('MatMul', '-')}, Softmax={op_counts.get('Softmax', '-')}.",
        f"- Estimated static GMACs: {total_gmacs:.3f}.",
        f"- Real NMS candidates: images={cand.get('images', '-')}, mean candidates/image={float(cand.get('candidate_mean', 0.0) or 0.0):.1f}.",
        f"- NEON NMS speedup: {speedup:.3f}x, mismatch samples={nms.get('mismatch_samples', '-')}.",
        f"- Best NCNN runtime option: packing={runtime_best.get('packing', '-')}, "
        f"threads={runtime_best.get('threads', '-')}, mean={float(runtime_best.get('mean_ms', 0.0) or 0.0):.3f} ms/img.",
        f"- Best packing=false runtime: threads={best_false.get('threads', '-')}, "
        f"mean={float(best_false.get('mean_ms', 0.0) or 0.0):.3f} ms/img.",
        f"- Packing layout speedup: {layout_speedup:.3f}x.",
        f"- Real-tensor best NCNN runtime option: packing={real_best.get('packing', '-')}, "
        f"threads={real_best.get('threads', '-')}, mean={float(real_best.get('mean_ms', 0.0) or 0.0):.3f} ms/img.",
        f"- Real-tensor packing layout speedup: {real_layout_speedup:.3f}x.",
        f"- Video-tensor best NCNN runtime option: packing={video_best.get('packing', '-')}, "
        f"threads={video_best.get('threads', '-')}, mean={float(video_best.get('mean_ms', 0.0) or 0.0):.3f} ms/frame.",
        f"- Video-tensor packing layout speedup: {video_layout_speedup:.3f}x.",
        "",
        "## Decision",
        "",
    ]
    if video_runtime_gate:
        lines.extend(
            [
                "- Video-tensor runtime gate passed: platform-aware NCNN packing/layout selection is the current core innovation candidate.",
                "- Keep NEON NMS as a negative result; it is correct but not faster on real candidates.",
                "- Next step: integrate packing=true into a native E2E video route with decode/preprocess/postprocess timing.",
            ]
        )
    elif real_runtime_gate:
        lines.extend(
            [
                "- Real-tensor runtime gate passed: platform-aware NCNN packing/layout selection is the current core innovation candidate.",
                "- Keep NEON NMS as a negative result; it is correct but not faster on real candidates.",
                "- Next step: integrate packing=true into the native inference route and run E2E video with real preprocessing/decode.",
            ]
        )
    elif runtime_gate:
        lines.extend(
            [
                "- Runtime gate passed: platform-aware NCNN packing/layout selection is a viable core innovation candidate.",
                "- Keep NEON NMS as a negative result; it is correct but not faster on real candidates.",
                "- Next step: expose packing/layout as a first-class route, run COCO consistency if output changes, and integrate the best option into the final native runner.",
            ]
        )
    elif nms_gate:
        lines.extend(
            [
                "- Gate passed: NEON NMS is a viable core sub-innovation.",
                "- Next step: integrate NEON postprocess into native NCNN video runner and run 100-frame E2E.",
            ]
        )
    else:
        lines.extend(
            [
                "- Gate not passed yet: do not claim NEON NMS as the final core innovation.",
                "- Next step: use the operator/runtime profile to target NCNN layout selection, native wrapper removal, decode/top-k fusion, or attention/structure ablation.",
            ]
        )
    lines.extend(
        [
            "",
            "## Evidence Files",
            "",
            f"- Layer/operator profile: `{args.profile_json}`",
            f"- Real NMS candidates: `{args.candidate_json}`",
            f"- NMS benchmark: `{args.nms_json}`",
            f"- NCNN runtime options: `{args.runtime_json}`",
            f"- NCNN real-tensor runtime options: `{args.runtime_real_json}`",
            f"- NCNN video-tensor runtime options: `{args.runtime_video_json}`",
            "- Human-readable reports: `docs/report/ncnn_layer_profile.md`, `docs/report/neon_postprocess_benchmark.md`",
        ]
    )
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")
    print(f"core innovation summary: {args.md}")


if __name__ == "__main__":
    main()

