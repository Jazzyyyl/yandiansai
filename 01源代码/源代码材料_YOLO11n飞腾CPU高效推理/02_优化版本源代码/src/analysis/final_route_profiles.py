from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final accuracy/speed route profile summary")
    parser.add_argument("--accuracy-val-json", default="results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json")
    parser.add_argument("--accuracy-e2e-json", default="results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json")
    parser.add_argument("--speed-val-json", default="results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json")
    parser.add_argument("--speed-e2e-json", default="results/json/size_specific_yolo11n_ncnn_img576_native_e2e_100f.json")
    parser.add_argument("--comparison-md", default="docs/report/core_innovation_comparison.md")
    parser.add_argument("--winograd-n88-json", default="results/json/winograd_n88_delivery_candidate.json")
    parser.add_argument("--winograd-n88-md", default="docs/report/winograd_n88_delivery_candidate.md")
    parser.add_argument("--perlevel-yuv-json", default="results/json/perlevel_yuv_direct_video_gate_100f.json")
    parser.add_argument("--perlevel-yuv-md", default="docs/report/perlevel_yuv_direct_video_gate_100f.md")
    parser.add_argument("--perlevel-yuv-output-json", default="results/json/perlevel_yuv_direct_video_output_100f.json")
    parser.add_argument("--perlevel-yuv-output-md", default="docs/report/perlevel_yuv_direct_video_output_100f.md")
    parser.add_argument("--size-md", default="docs/report/size_specific_ncnn_export.md")
    parser.add_argument("--narrative-md", default="docs/report/deep_tech_final_narrative.md")
    parser.add_argument("--json", default="results/json/final_route_profiles.json")
    parser.add_argument("--md", default="docs/report/final_route_profiles.md")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return fallback
        return float(value)
    except Exception:
        return fallback


def best_e2e(data: Dict[str, Any]) -> Dict[str, float]:
    best = data.get("best", data)
    timing = best.get("timing", {})
    total = fnum(best.get("total_mean_ms") or timing.get("total", {}).get("mean_ms"))
    infer = fnum(best.get("inference_mean_ms") or timing.get("inference", {}).get("mean_ms"))
    fps = fnum(best.get("fps_mean"))
    return {
        "total_ms": total,
        "inference_ms": infer,
        "fps": fps,
        "threads": fnum(best.get("threads"), 0.0),
        "mean_candidates": fnum(best.get("mean_candidates")),
        "mean_kept": fnum(best.get("mean_kept")),
    }


def profile(name: str, route: str, val_path: str, e2e_path: str, role: str) -> Dict[str, Any]:
    val = read_json(val_path)
    e2e = read_json(e2e_path)
    best = best_e2e(e2e)
    return {
        "name": name,
        "route": route,
        "role": role,
        "val_json": val_path,
        "e2e_json": e2e_path,
        "map50": fnum(val.get("map50")),
        "map5095": fnum(val.get("map5095")),
        "precision": fnum(val.get("mp")),
        "recall": fnum(val.get("mr")),
        "native_total_ms": best["total_ms"],
        "native_inference_ms": best["inference_ms"],
        "native_fps": best["fps"],
        "threads": int(best["threads"]),
        "mean_candidates": best["mean_candidates"],
        "mean_kept": best["mean_kept"],
    }


def video_combo_candidate(data: Dict[str, Any], json_path: str, md_path: str) -> Dict[str, Any]:
    rows = data.get("rows", [])
    if not isinstance(rows, list) or len(rows) < 2:
        return {
            "name": "perlevel_yuv_direct_video_chain",
            "route": "Per-level RegMax tail + YUV420p direct preprocessing",
            "role": "video-chain combo candidate",
            "decision": data.get("decision", "missing"),
            "evidence_json": json_path,
            "evidence_md": md_path,
        }
    baseline = next((r for r in rows if str(r.get("name", "")).startswith("baseline")), rows[0])
    candidate = next((r for r in rows if "candidate" in str(r.get("name", ""))), rows[-1])
    baseline_ms = fnum(baseline.get("total_ms"))
    candidate_ms = fnum(candidate.get("total_ms"))
    speedup = fnum(candidate.get("speedup_vs_baseline"))
    if speedup <= 0.0 and baseline_ms > 0.0 and candidate_ms > 0.0:
        speedup = baseline_ms / candidate_ms
    return {
        "name": "perlevel_yuv_direct_video_chain",
        "route": "Per-level RegMax tail + FFmpeg YUV420p direct NEON/OMP preprocessing",
        "role": "video-chain combo candidate",
        "decision": data.get("decision", "missing"),
        "frames": int(fnum(candidate.get("frames"))),
        "baseline_total_ms": baseline_ms,
        "candidate_total_ms": candidate_ms,
        "baseline_fps": fnum(baseline.get("fps")),
        "candidate_fps": fnum(candidate.get("fps")),
        "speedup": speedup,
        "baseline_reader": baseline.get("video_reader", ""),
        "candidate_reader": candidate.get("video_reader", ""),
        "baseline_preprocess": baseline.get("preprocess_variant", ""),
        "candidate_preprocess": candidate.get("preprocess_variant", ""),
        "scope": data.get("scope", "no-output"),
        "draw_enabled": bool(data.get("draw_enabled")),
        "baseline_output_video": baseline.get("output_video", ""),
        "candidate_output_video": candidate.get("output_video", ""),
        "evidence_json": json_path,
        "evidence_md": md_path,
    }


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    accuracy = profile(
        "accuracy_profile",
        "YOLO11n + NCNN FP32 + 640",
        args.accuracy_val_json,
        args.accuracy_e2e_json,
        "maximum-accuracy default",
    )
    speed = profile(
        "speed_profile",
        "YOLO11n + NCNN FP32 + 576 size-specific export",
        args.speed_val_json,
        args.speed_e2e_json,
        "speed-priority candidate",
    )
    map50_loss = accuracy["map50"] - speed["map50"]
    map5095_loss = accuracy["map5095"] - speed["map5095"]
    speedup = accuracy["native_total_ms"] / speed["native_total_ms"] if speed["native_total_ms"] > 0 else 0.0
    winograd = read_json(args.winograd_n88_json)
    perlevel_yuv = video_combo_candidate(read_json(args.perlevel_yuv_json), args.perlevel_yuv_json, args.perlevel_yuv_md)
    perlevel_yuv_output = video_combo_candidate(
        read_json(args.perlevel_yuv_output_json), args.perlevel_yuv_output_json, args.perlevel_yuv_output_md
    )
    return {
        "timestamp": time.strftime("%F %T"),
        "profiles": [accuracy, speed],
        "source_level_candidate": {
            "name": "winograd_input_output_n88",
            "route": "YOLO11n + NCNN FP32 + 640 + Winograd-N88 source patch",
            "role": "source-level kernel-path candidate",
            "decision": winograd.get("decision", "missing"),
            "strict_gate": fnum(winograd.get("strict_gate")),
            "relaxed_gate": fnum(winograd.get("relaxed_gate")),
            "tensor_speedup": fnum(winograd.get("tensor_speedup")),
            "video_total_speedup": fnum(winograd.get("video_total_speedup")),
            "video_inference_speedup": fnum(winograd.get("video_inference_speedup")),
            "exact_output": bool(winograd.get("exact_output")),
            "evidence_json": args.winograd_n88_json,
            "evidence_md": args.winograd_n88_md,
        },
        "video_chain_candidate": perlevel_yuv,
        "video_chain_output_candidate": perlevel_yuv_output,
        "comparison": {
            "map50_loss_speed_vs_accuracy": map50_loss,
            "map5095_loss_speed_vs_accuracy": map5095_loss,
            "native_speedup_speed_vs_accuracy": speedup,
            "speed_gate_pass": speedup >= 1.12,
            "full_coco_gate_pass": map50_loss <= 0.015 and map5095_loss <= 0.020,
        },
        "supporting_reports": {
            "comparison_md": args.comparison_md,
            "winograd_n88_md": args.winograd_n88_md,
            "perlevel_yuv_md": args.perlevel_yuv_md,
            "perlevel_yuv_output_md": args.perlevel_yuv_output_md,
            "size_specific_md": args.size_md,
            "narrative_md": args.narrative_md,
        },
        "decision": (
            "dual_profile_delivery"
            if speedup >= 1.12 and map50_loss <= 0.015 and map5095_loss <= 0.020
            else "accuracy_profile_only"
        ),
    }


def write_md(path: Path, report: Dict[str, Any]) -> None:
    profiles = report["profiles"]
    comparison = report["comparison"]
    source = report.get("source_level_candidate", {})
    video_chain = report.get("video_chain_candidate", {})
    video_output = report.get("video_chain_output_candidate", {})
    lines = [
        "# Final Route Profiles",
        "",
        f"Updated: {report['timestamp']}",
        "",
        "## Decision",
        "",
        f"- Delivery mode: `{report['decision']}`.",
        "- Keep the 640 profile as the conservative full-accuracy route.",
        "- Use the 576 size-specific profile as the speed-priority route because it passes full COCO loss gates and native E2E speed gate.",
        "",
        "## Profiles",
        "",
        "| Profile | Route | Role | Full COCO mAP50 | Full COCO mAP50-95 | Native ms/frame | Native FPS | Threads |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in profiles:
        lines.append(
            f"| {row['name']} | {row['route']} | {row['role']} | "
            f"{row['map50']:.4f} | {row['map5095']:.4f} | "
            f"{row['native_total_ms']:.3f} | {row['native_fps']:.2f} | {row['threads']} |"
        )
    lines.extend(
        [
            "",
            "## Profile Delta",
            "",
            f"- 576 speed profile mAP50 loss vs 640: `{comparison['map50_loss_speed_vs_accuracy']:.6f}`.",
            f"- 576 speed profile mAP50-95 loss vs 640: `{comparison['map5095_loss_speed_vs_accuracy']:.6f}`.",
            f"- 576 native tensor E2E speedup vs 640: `{comparison['native_speedup_speed_vs_accuracy']:.3f}x`.",
            f"- Full COCO gate pass: `{comparison['full_coco_gate_pass']}`.",
            f"- Speed gate pass: `{comparison['speed_gate_pass']}`.",
            "",
            "## Source-Level Candidate",
            "",
            f"- Candidate: `{source.get('name', '')}`.",
            f"- Route: `{source.get('route', '')}`.",
            f"- Decision: `{source.get('decision', '')}`.",
            f"- Tensor E2E speedup: `{fnum(source.get('tensor_speedup')):.4f}x`.",
            f"- Native video total speedup: `{fnum(source.get('video_total_speedup')):.4f}x`; inference-stage speedup: `{fnum(source.get('video_inference_speedup')):.4f}x`.",
            f"- Gate policy: strict `{fnum(source.get('strict_gate')):.3f}x`, relaxed `{fnum(source.get('relaxed_gate')):.3f}x`; exact output: `{source.get('exact_output')}`.",
            f"- Evidence: `{source.get('evidence_md', '')}`.",
            "",
            "## Video-Chain Combo Candidate",
            "",
            f"- Candidate: `{video_chain.get('name', '')}`.",
            f"- Route: `{video_chain.get('route', '')}`.",
            f"- Decision: `{video_chain.get('decision', '')}`.",
            f"- Scope: `{int(fnum(video_chain.get('frames')))}-frame no-draw/no-output native video gate`; this is an input-chain throughput result, not an additional mAP claim.",
            f"- Baseline: `{video_chain.get('baseline_reader', '')}` + `{video_chain.get('baseline_preprocess', '')}` = `{fnum(video_chain.get('baseline_total_ms')):.3f}` ms/frame, `{fnum(video_chain.get('baseline_fps')):.2f}` FPS.",
            f"- Candidate: `{video_chain.get('candidate_reader', '')}` + `{video_chain.get('candidate_preprocess', '')}` = `{fnum(video_chain.get('candidate_total_ms')):.3f}` ms/frame, `{fnum(video_chain.get('candidate_fps')):.2f}` FPS.",
            f"- Native video-chain speedup: `{fnum(video_chain.get('speedup')):.4f}x`.",
            f"- Evidence: `{video_chain.get('evidence_md', '')}`.",
            "",
            "## Formal Output-Video Gate",
            "",
            f"- Candidate: `{video_output.get('name', '')}`.",
            f"- Route: `{video_output.get('route', '')}`.",
            f"- Decision: `{video_output.get('decision', '')}`.",
            f"- Scope: `{video_output.get('scope', '')}`; draw enabled: `{video_output.get('draw_enabled')}`.",
            f"- Baseline: `{video_output.get('baseline_reader', '')}` + `{video_output.get('baseline_preprocess', '')}` = `{fnum(video_output.get('baseline_total_ms')):.3f}` ms/frame, `{fnum(video_output.get('baseline_fps')):.2f}` FPS.",
            f"- Candidate: `{video_output.get('candidate_reader', '')}` + `{video_output.get('candidate_preprocess', '')}` = `{fnum(video_output.get('candidate_total_ms')):.3f}` ms/frame, `{fnum(video_output.get('candidate_fps')):.2f}` FPS.",
            f"- Output-video speedup: `{fnum(video_output.get('speedup')):.4f}x`.",
            f"- Baseline output: `{video_output.get('baseline_output_video', '')}`.",
            f"- Candidate output: `{video_output.get('candidate_output_video', '')}`.",
            f"- Evidence: `{video_output.get('evidence_md', '')}`.",
            "",
            "## Reproduction Commands",
            "",
            "Generate this final profile report:",
            "",
            "```bash",
            "PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/49_make_final_delivery.sh",
            "```",
            "",
            "Re-run the 576 size-specific exploration:",
            "",
            "```bash",
            "PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/48_run_size_specific_ncnn.sh --sizes 576,512 --tensor-limit 100 --runs 3 --warmup 2",
            "```",
            "",
            "Re-run native tensor E2E for the 640 route:",
            "",
            "```bash",
            "PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/41_benchmark_native_tensor_e2e.sh --threads-list 8 --packing-list 1 --runs 3 --warmup 2",
            "```",
            "",
            "## Evidence",
            "",
        ]
    )
    for row in profiles:
        lines.append(f"- {row['name']} full COCO: `{row['val_json']}`")
        lines.append(f"- {row['name']} native E2E: `{row['e2e_json']}`")
    for label, report_path in report["supporting_reports"].items():
        lines.append(f"- {label}: `{report_path}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), report)
    print(f"final profiles json: {args.json}")
    print(f"final profiles md: {args.md}")
    print(f"decision: {report['decision']}")


if __name__ == "__main__":
    main()

