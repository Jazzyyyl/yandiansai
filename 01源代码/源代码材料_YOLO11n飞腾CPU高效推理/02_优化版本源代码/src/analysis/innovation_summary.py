from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final optimization and innovation summary")
    parser.add_argument("--accuracy-gate", default="results/json/accuracy_gate_coco_val2017_full.json")
    parser.add_argument("--video-json", default="results/json/video_benchmark_real_final.json")
    parser.add_argument("--video-fallback-json", default="results/json/video_benchmark_real.json")
    parser.add_argument("--thread-json", default="results/json/thread_affinity_optimization.json")
    parser.add_argument("--breakdown-json", default="results/json/pipeline_stage_breakdown.json")
    parser.add_argument("--consistency-json", default="results/json/ort_ncnn_consistency_20.json")
    parser.add_argument("--md", default="docs/report/final_innovation_summary.md")
    return parser.parse_args()


def load_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def pick_video_json(primary: str, fallback: str) -> Dict[str, Any]:
    primary_data = load_json(primary)
    if primary_data:
        primary_data["_source"] = primary
        return primary_data
    fallback_data = load_json(fallback)
    if fallback_data:
        fallback_data["_source"] = fallback
    return fallback_data


def find_gate_row(gate: Dict[str, Any], candidate: str) -> Optional[Dict[str, Any]]:
    for row in gate.get("rows", []):
        if row.get("candidate") == candidate:
            return row
    return None


def best_video_row(video: Dict[str, Any], candidate: str = "") -> Optional[Dict[str, Any]]:
    rows = [r for r in video.get("rows", []) if r.get("status") == "ok"]
    if candidate:
        rows = [r for r in rows if r.get("candidate") == candidate]
    if not rows:
        return None
    return min(rows, key=lambda r: float(r.get("mean_ms", 1e18)))


def pct_speedup(old_ms: float, new_ms: float) -> float:
    if old_ms <= 0 or new_ms <= 0:
        return 0.0
    return (old_ms / new_ms - 1.0) * 100.0


def fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def write_markdown(path: Path, args: argparse.Namespace, gate: Dict[str, Any], video: Dict[str, Any], thread: Dict[str, Any], breakdown: Dict[str, Any], consistency: Dict[str, Any]) -> None:
    default_route = gate.get("default_route", "yolo11n_ncnn_fp32")
    ncnn = find_gate_row(gate, "yolo11n_ncnn_fp32")
    ort = find_gate_row(gate, "yolo11n_ort_fp32")
    pytorch = find_gate_row(gate, "yolo11n_pytorch_fp32")
    int8 = find_gate_row(gate, "yolo11n_ort_int8")
    video_default = best_video_row(video, str(default_route))
    video_fastest = best_video_row(video)
    ncnn_ms = float(ncnn.get("inference_ms", 0.0)) if ncnn else 0.0
    ort_ms = float(ort.get("inference_ms", 0.0)) if ort else 0.0
    pytorch_ms = float(pytorch.get("inference_ms", 0.0)) if pytorch else 0.0
    lines = [
        "# Final Optimization and Innovation Summary",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Final Route",
        "",
        f"- Selected route: `{default_route}`.",
        "- Accuracy evidence: COCO val2017 full public standard benchmark.",
        "- Performance evidence: image inference, video end-to-end benchmark, thread scan, and pipeline stage analysis.",
        "",
        "## Accuracy and Speed Evidence",
        "",
        "| Route | mAP50 | mAP50-95 | Image inference ms | Decision |",
        "|---|---:|---:|---:|---|",
    ]
    for candidate in ["yolo11n_pytorch_fp32", "yolo11n_ort_fp32", "yolo11n_ncnn_fp32", "yolo11n_ort_int8", "legacy_small_model_ncnn_fp32"]:
        row = find_gate_row(gate, candidate)
        if not row:
            continue
        lines.append(
            f"| {candidate} | {fmt(row.get('map50'))} | {fmt(row.get('map5095'))} | "
            f"{fmt(row.get('inference_ms'), 2)} | {row.get('decision', '-')} |"
        )
    if ncnn and ort:
        lines.extend(
            [
                "",
                "## Quantified Improvements",
                "",
                f"- ORT FP32 to NCNN FP32 image inference speedup: {pct_speedup(ort_ms, ncnn_ms):.1f}% "
                f"({ort_ms:.2f} ms -> {ncnn_ms:.2f} ms).",
                f"- NCNN mAP50 loss vs ORT FP32: {fmt(ncnn.get('map50_loss'))}; "
                f"mAP50-95 loss: {fmt(ncnn.get('map5095_loss'))}.",
            ]
        )
    if pytorch and ncnn:
        lines.append(f"- PyTorch to NCNN image inference speedup: {pct_speedup(pytorch_ms, ncnn_ms):.1f}%.")
    if int8:
        lines.append("- Current INT8 QDQ route is kept as ablation because it did not satisfy the speed/accuracy gate.")
    lines.extend(["", "## Video and Thread Evidence", ""])
    if video_default:
        lines.append(
            f"- Best default-route video row: threads={video_default.get('threads')}, "
            f"{float(video_default.get('mean_ms', 0.0)):.2f} ms/frame, {float(video_default.get('fps', 0.0)):.2f} FPS."
        )
    if video_fastest:
        lines.append(
            f"- Fastest measured video row: `{video_fastest.get('candidate')}`, threads={video_fastest.get('threads')}, "
            f"{float(video_fastest.get('mean_ms', 0.0)):.2f} ms/frame, {float(video_fastest.get('fps', 0.0)):.2f} FPS."
        )
    if thread.get("rows"):
        best_default = [r for r in thread["rows"] if r.get("candidate") == default_route]
        if best_default:
            best = min(best_default, key=lambda r: float(r.get("mean_ms", 1e18)))
            lines.append(f"- Selected default-route thread count from scan: `{best.get('threads')}`.")
    lines.extend(
        [
            "",
            "## Innovation Points",
            "",
            "1. Public-standard accuracy gate: every optimization route is judged against COCO val2017 full and not accepted by speed alone.",
            "2. Backend migration path: PyTorch baseline -> ONNX Runtime CPU -> NCNN CPU, measured on the target Phytium aarch64 CPU.",
            "3. Loss-bounded optimization: NCNN is adopted only because its full-COCO mAP loss is within the preset threshold.",
            "4. Negative-result discipline: the current INT8 QDQ route is rejected from the main route despite being an optimization candidate.",
            "5. Pipeline-level profiling: image inference, video E2E, per-stage timing, CPU/memory sampling, and thread scan are separated.",
            "6. Consistency validation: ORT and NCNN are compared at raw tensor and detection levels to reduce backend drift risk.",
        ]
    )
    if consistency.get("aggregate"):
        agg = consistency["aggregate"]
        lines.extend(
            [
                "",
                "## Consistency Snapshot",
                "",
                f"- Images: {agg.get('images')}",
                f"- Mean matched IoU: {fmt(agg.get('mean_iou'))}",
                f"- Mean class match rate: {fmt(agg.get('class_match_rate'))}",
            ]
        )
    lines.extend(
        [
            "",
            "## Evidence Index",
            "",
            f"- Accuracy gate: `{args.accuracy_gate}`",
            f"- Video benchmark: `{video.get('_source', args.video_json)}`",
            f"- Thread scan: `{args.thread_json}`",
            f"- Pipeline breakdown: `{args.breakdown_json}`",
            f"- ORT/NCNN consistency: `{args.consistency_json}`",
            "",
            "## Claims Not Made",
            "",
            "- Demo video FPS is not used as mAP evidence.",
            "- INT8 is not claimed as the final route until it simultaneously improves speed and passes the public accuracy gate.",
            "- YOLO26n is not included until the weight/export path is available and can enter the same benchmark matrix.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    gate = load_json(args.accuracy_gate)
    video = pick_video_json(args.video_json, args.video_fallback_json)
    thread = load_json(args.thread_json)
    breakdown = load_json(args.breakdown_json)
    consistency = load_json(args.consistency_json)
    if not gate:
        raise FileNotFoundError(args.accuracy_gate)
    write_markdown(Path(args.md), args, gate, video, thread, breakdown, consistency)
    print(f"innovation summary md: {args.md}")


if __name__ == "__main__":
    main()

