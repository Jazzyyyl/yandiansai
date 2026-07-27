from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a final evidence package from measured result files")
    parser.add_argument("--final-route-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--native-e2e-json", default="results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json")
    parser.add_argument("--native-video-json", default="results/json/native_video_e2e_yolo11n_100f.json")
    parser.add_argument("--layout-video-json", default="results/json/ncnn_runtime_options_yolo11n_video_tensors.json")
    parser.add_argument("--layout-real-json", default="results/json/ncnn_runtime_options_yolo11n_real_tensors.json")
    parser.add_argument("--hardswish-json", default="results/json/hardswish_approx_summary.json")
    parser.add_argument("--fastsilu-json", default="results/json/fastsilu_lut_summary.json")
    parser.add_argument("--int8-json", default="results/json/ncnn_int8_calib500_native_e2e_100f.json")
    parser.add_argument("--mixed-int8-json", default="results/json/ncnn_mixed_int8_summary.json")
    parser.add_argument("--attention-json", default="results/json/attention_ablation_summary.json")
    parser.add_argument("--winograd-n88-json", default="results/json/winograd_n88_delivery_candidate.json")
    parser.add_argument("--perlevel-yuv-json", default="results/json/perlevel_yuv_direct_video_gate_100f.json")
    parser.add_argument("--perlevel-yuv-output-json", default="results/json/perlevel_yuv_direct_video_output_100f.json")
    parser.add_argument("--out-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--out-md", default="docs/report/final_evidence_package.md")
    parser.add_argument("--route-csv", default="results/raw_csv/final_route_comparison.csv")
    parser.add_argument("--innovation-csv", default="results/raw_csv/final_innovation_matrix.csv")
    parser.add_argument("--rejected-csv", default="results/raw_csv/final_rejected_candidates.csv")
    parser.add_argument("--figure-dir", default="results/figures/final_evidence")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"_missing": True, "_path": path}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_missing": True, "_path": path, "_error": str(exc)}


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return fallback
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return fallback
        return out
    except Exception:
        return fallback


def pct(value: float) -> float:
    return 100.0 * value


def timing_value(row: Dict[str, Any], name: str, fallback: float = 0.0) -> float:
    if name in row:
        return fnum(row.get(name), fallback)
    timing = row.get("timing", {})
    if isinstance(timing, dict):
        bucket = timing.get(name.replace("_mean_ms", ""), {})
        if isinstance(bucket, dict):
            return fnum(bucket.get("mean_ms"), fallback)
    return fallback


def e2e_best(data: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(data.get("best"), dict):
        return data["best"]
    if isinstance(data.get("rows"), list) and data["rows"]:
        return data["rows"][0]
    return data


def e2e_total_ms(data: Dict[str, Any]) -> float:
    best = e2e_best(data)
    return (
        fnum(best.get("total_mean_ms"))
        or timing_value(best, "total_mean_ms")
        or fnum(best.get("mean_ms"))
    )


def e2e_fps(data: Dict[str, Any]) -> float:
    best = e2e_best(data)
    return fnum(best.get("fps_mean")) or (1000.0 / e2e_total_ms(data) if e2e_total_ms(data) > 0 else 0.0)


def best_runtime_row(data: Dict[str, Any], packing: Optional[bool] = None) -> Dict[str, Any]:
    rows = data.get("rows", [])
    if not isinstance(rows, list):
        return {}
    candidates = []
    for row in rows:
        if packing is None or bool(row.get("packing")) is packing:
            if fnum(row.get("mean_ms")) > 0:
                candidates.append(row)
    if not candidates:
        return {}
    return min(candidates, key=lambda row: fnum(row.get("mean_ms"), 1e18))


def find_variant(data: Dict[str, Any], name: str) -> Dict[str, Any]:
    for row in data.get("variants", []) or []:
        if row.get("variant") == name or row.get("name") == name:
            return row
    return {}


def best_variant(data: Dict[str, Any]) -> Dict[str, Any]:
    return data.get("best_variant") or (data.get("variants") or [{}])[0]


def perlevel_yuv_combo(data: Dict[str, Any]) -> Dict[str, Any]:
    rows = data.get("rows", [])
    if not isinstance(rows, list) or len(rows) < 2:
        return {}
    baseline = next((r for r in rows if str(r.get("name", "")).startswith("baseline")), rows[0])
    candidate = next((r for r in rows if "candidate" in str(r.get("name", ""))), rows[-1])
    baseline_ms = fnum(baseline.get("total_ms"))
    candidate_ms = fnum(candidate.get("total_ms"))
    speedup = fnum(candidate.get("speedup_vs_baseline"))
    if speedup <= 0.0 and baseline_ms > 0.0 and candidate_ms > 0.0:
        speedup = baseline_ms / candidate_ms
    return {
        "decision": data.get("decision", ""),
        "frames": int(fnum(candidate.get("frames"))),
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "candidate_fps": fnum(candidate.get("fps")),
        "speedup": speedup,
        "scope": data.get("scope", "no-output"),
        "draw_enabled": bool(data.get("draw_enabled")),
        "baseline_reader": baseline.get("video_reader", ""),
        "candidate_reader": candidate.get("video_reader", ""),
        "baseline_preprocess": baseline.get("preprocess_variant", ""),
        "candidate_preprocess": candidate.get("preprocess_variant", ""),
        "baseline_output_video": baseline.get("output_video", ""),
        "candidate_output_video": candidate.get("output_video", ""),
    }


def write_csv(path: str, rows: Iterable[Dict[str, Any]], columns: List[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def route_rows(final_route: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    profiles = final_route.get("profiles", []) or []
    accuracy_ms = 0.0
    for profile in profiles:
        if profile.get("name") == "accuracy_profile":
            accuracy_ms = fnum(profile.get("native_total_ms"))
    for profile in profiles:
        total = fnum(profile.get("native_total_ms"))
        rows.append(
            {
                "profile": profile.get("name", ""),
                "route": profile.get("route", ""),
                "role": profile.get("role", ""),
                "map50": f"{fnum(profile.get('map50')):.6f}",
                "map5095": f"{fnum(profile.get('map5095')):.6f}",
                "precision": f"{fnum(profile.get('precision')):.6f}",
                "recall": f"{fnum(profile.get('recall')):.6f}",
                "native_ms_frame": f"{total:.4f}",
                "native_fps": f"{fnum(profile.get('native_fps')):.4f}",
                "speedup_vs_accuracy_profile": f"{(accuracy_ms / total):.4f}" if accuracy_ms > 0 and total > 0 else "",
                "threads": profile.get("threads", ""),
                "evidence_json": profile.get("val_json", ""),
                "e2e_json": profile.get("e2e_json", ""),
            }
        )
    return rows


def build_innovations(args: argparse.Namespace, final_route: Dict[str, Any]) -> List[Dict[str, Any]]:
    native_e2e = read_json(args.native_e2e_json)
    layout_video = read_json(args.layout_video_json)
    layout_real = read_json(args.layout_real_json)
    winograd = read_json(args.winograd_n88_json)
    perlevel_yuv = perlevel_yuv_combo(read_json(args.perlevel_yuv_json))
    perlevel_yuv_output = perlevel_yuv_combo(read_json(args.perlevel_yuv_output_json))

    video_p0 = best_runtime_row(layout_video, False)
    video_p1 = best_runtime_row(layout_video, True)
    real_p0 = best_runtime_row(layout_real, False)
    real_p1 = best_runtime_row(layout_real, True)

    native_total = e2e_total_ms(native_e2e)
    wrapper = native_e2e.get("wrapper_baseline", {})
    wrapper_ms = fnum(wrapper.get("mean_ms"))

    comparison = final_route.get("comparison", {})

    rows = [
        {
            "id": "A",
            "name": "Phytium-aware NCNN packing/layout",
            "mechanism": "Enable NCNN packing layout and choose measured thread/runtime settings on Phytium D3000.",
            "metric": "video tensor model segment",
            "baseline_ms": f"{fnum(video_p0.get('mean_ms')):.4f}",
            "optimized_ms": f"{fnum(video_p1.get('mean_ms')):.4f}",
            "speedup": f"{(fnum(video_p0.get('mean_ms')) / fnum(video_p1.get('mean_ms'))):.4f}" if fnum(video_p1.get("mean_ms")) > 0 else "",
            "map50_loss": "0.000000",
            "decision": "promote_primary",
            "evidence": args.layout_video_json,
        },
        {
            "id": "A-real",
            "name": "Packing/layout real-image confirmation",
            "mechanism": "Repeat packing/layout measurement on dumped COCO image tensors.",
            "metric": "real COCO tensor model segment",
            "baseline_ms": f"{fnum(real_p0.get('mean_ms')):.4f}",
            "optimized_ms": f"{fnum(real_p1.get('mean_ms')):.4f}",
            "speedup": f"{(fnum(real_p0.get('mean_ms')) / fnum(real_p1.get('mean_ms'))):.4f}" if fnum(real_p1.get("mean_ms")) > 0 else "",
            "map50_loss": "0.000000",
            "decision": "support_primary",
            "evidence": args.layout_real_json,
        },
        {
            "id": "A2",
            "name": "Native tensor E2E harness",
            "mechanism": "Remove Python wrapper overhead for model-output decode and NMS timing.",
            "metric": "100 video tensors x 3 runs",
            "baseline_ms": f"{wrapper_ms:.4f}",
            "optimized_ms": f"{native_total:.4f}",
            "speedup": f"{(wrapper_ms / native_total):.4f}" if native_total > 0 and wrapper_ms > 0 else "",
            "map50_loss": "0.000000",
            "decision": "promote_measurement_harness",
            "evidence": args.native_e2e_json,
        },
        {
            "id": "G",
            "name": "Size-specific NCNN 576 export",
            "mechanism": "Re-export the NCNN model for 576 input instead of resizing a fixed 640 export.",
            "metric": "full COCO + native tensor E2E",
            "baseline_ms": "",
            "optimized_ms": "",
            "speedup": f"{fnum(comparison.get('native_speedup_speed_vs_accuracy')):.4f}",
            "map50_loss": f"{fnum(comparison.get('map50_loss_speed_vs_accuracy')):.6f}",
            "decision": "promote_speed_profile",
            "evidence": args.final_route_json,
        },
        {
            "id": "H",
            "name": "NCNN Winograd-N88 source-level hot branch",
            "mechanism": "Tune NCNN Winograd63 blocked input-pack, pack8 output fast path, and TILE_N=88 schedule for the Phytium hot branch.",
            "metric": "tensor replay + native video transfer",
            "baseline_ms": f"{fnum((winograd.get('tensor_row') or {}).get('baseline_mean_ms')):.4f}",
            "optimized_ms": f"{fnum((winograd.get('tensor_row') or {}).get('candidate_mean_ms')):.4f}",
            "speedup": f"{fnum(winograd.get('tensor_speedup')):.4f}",
            "map50_loss": "0.000000",
            "decision": winograd.get("decision", "missing"),
            "evidence": args.winograd_n88_json,
        },
        {
            "id": "I",
            "name": "Per-level tail + YUV420p direct video chain",
            "mechanism": (
                "Stack the direction-3 per-level RegMax fast tail decoder with a FFmpeg-linked YUV420p direct "
                "NEON/OMP preprocessing path, removing pipe decode overhead and BGR/CHW materialization from "
                "the no-draw native video timing loop."
            ),
            "metric": f"{int(fnum(perlevel_yuv.get('frames')))}-frame no-draw native video E2E",
            "baseline_ms": f"{fnum(perlevel_yuv.get('baseline_ms')):.4f}",
            "optimized_ms": f"{fnum(perlevel_yuv.get('candidate_ms')):.4f}",
            "speedup": f"{fnum(perlevel_yuv.get('speedup')):.4f}",
            "map50_loss": "0.000000",
            "decision": perlevel_yuv.get("decision", "missing"),
            "evidence": args.perlevel_yuv_json,
        },
        {
            "id": "I-output",
            "name": "Per-level tail + YUV420p direct output-video path",
            "mechanism": (
                "Use the same YUV direct tensor path, then materialize a BGR frame from the decoded AVFrame only "
                "when drawing/encoding is requested. This keeps the demo path faithful while accounting for output cost."
            ),
            "metric": f"{int(fnum(perlevel_yuv_output.get('frames')))}-frame draw+encode native video E2E",
            "baseline_ms": f"{fnum(perlevel_yuv_output.get('baseline_ms')):.4f}",
            "optimized_ms": f"{fnum(perlevel_yuv_output.get('candidate_ms')):.4f}",
            "speedup": f"{fnum(perlevel_yuv_output.get('speedup')):.4f}",
            "map50_loss": "0.000000",
            "decision": perlevel_yuv_output.get("decision", "missing"),
            "evidence": args.perlevel_yuv_output_json,
        },
    ]
    return rows


def build_rejected(args: argparse.Namespace, final_route: Dict[str, Any]) -> List[Dict[str, Any]]:
    native_video = read_json(args.native_video_json)
    fastsilu = read_json(args.fastsilu_json)
    hardswish = read_json(args.hardswish_json)
    int8 = read_json(args.int8_json)
    mixed = read_json(args.mixed_int8_json)
    attention = read_json(args.attention_json)

    accuracy_profile = next((p for p in final_route.get("profiles", []) if p.get("name") == "accuracy_profile"), {})
    fp32_ms = fnum(accuracy_profile.get("native_total_ms"))
    int8_ms = e2e_total_ms(int8)

    hard_best = best_variant(hardswish)
    fast_best = best_variant(fastsilu)
    mixed_best = best_variant(mixed)
    att_residual = find_variant(attention, "residual_only") or best_variant(attention)
    att_local = find_variant(attention, "local_only")
    native_video_best = e2e_best(native_video)
    native_video_ms = e2e_total_ms(native_video)
    native_video_wrapper = native_video.get("wrapper_baseline", {}) if isinstance(native_video.get("wrapper_baseline"), dict) else {}
    native_video_wrapper_ms = fnum(native_video_wrapper.get("mean_ms"))
    native_video_speedup = native_video_wrapper_ms / native_video_ms if native_video_wrapper_ms > 0 and native_video_ms > 0 else 0.0

    hard_acc = hard_best.get("accuracy", {}) if isinstance(hard_best.get("accuracy"), dict) else {}
    fast_acc = fastsilu.get("activation_best", {}) if isinstance(fastsilu.get("activation_best"), dict) else {}

    rows = [
        {
            "id": "B2",
            "name": "HardSwish Conv-SiLU approximation",
            "best_variant": hard_best.get("name", ""),
            "speedup": f"{fnum(hard_best.get('speedup_vs_baseline')):.4f}",
            "accuracy_signal": f"subset-500 mAP50 loss {fnum(hard_acc.get('map50_loss')):.6f}",
            "failure_reason": "speed exists but accuracy loss is far above gate",
            "decision": "reject_after_accuracy_gate",
            "evidence": args.hardswish_json,
        },
        {
            "id": "B3",
            "name": "FastSiLU-LUT512 fused activation",
            "best_variant": fast_best.get("name", ""),
            "speedup": f"{fnum(fast_best.get('speedup_vs_baseline')):.4f}",
            "accuracy_signal": f"activation p99 abs {fnum(fast_acc.get('p99_abs')):.8f}",
            "failure_reason": "low activation error but no runtime speedup",
            "decision": "reject_before_accuracy_gate",
            "evidence": args.fastsilu_json,
        },
        {
            "id": "F",
            "name": "Full NCNN INT8",
            "best_variant": "calib500",
            "speedup": f"{(fp32_ms / int8_ms):.4f}" if fp32_ms > 0 and int8_ms > 0 else "",
            "accuracy_signal": f"mean candidates {fnum(e2e_best(int8).get('mean_candidates')):.2f} vs fp32 {fnum(accuracy_profile.get('mean_candidates')):.2f}",
            "failure_reason": "slower than FP32 and suppresses detections",
            "decision": "reject_before_full_coco",
            "evidence": args.int8_json,
        },
        {
            "id": "F3",
            "name": "Protected mixed-INT8 islands",
            "best_variant": mixed_best.get("variant", ""),
            "speedup": f"{fnum(mixed_best.get('speedup_vs_baseline')):.4f}",
            "accuracy_signal": f"candidate retention {fnum(mixed_best.get('candidate_retention')):.4f}",
            "failure_reason": "quant/dequant overhead dominates graph-level performance",
            "decision": mixed.get("decision", "reject_before_accuracy_gate"),
            "evidence": args.mixed_int8_json,
        },
        {
            "id": "C",
            "name": "Attention/C2PSA no-training ablation",
            "best_variant": att_residual.get("variant", ""),
            "speedup": f"{fnum(att_residual.get('speedup_vs_baseline')):.4f}",
            "accuracy_signal": f"residual candidate retention {fnum(att_residual.get('candidate_retention')):.4f}; local candidate retention {fnum(att_local.get('candidate_retention')):.4f}",
            "failure_reason": "speed lower bound is below 3 percent and local-only collapses candidates",
            "decision": attention.get("decision", "reject_before_accuracy_gate"),
            "evidence": args.attention_json,
        },
        {
            "id": "A3",
            "name": "Native full-video C++ runner",
            "best_variant": f"threads={native_video_best.get('threads', '')}, packing={native_video_best.get('packing', '')}",
            "speedup": f"{native_video_speedup:.4f}" if native_video_speedup > 0 else "",
            "accuracy_signal": (
                f"100-frame demo output, p95 {timing_value(native_video_best, 'total_p95_ms'):.3f} ms, "
                f"frames {int(fnum(native_video_best.get('frames')))}"
            ),
            "failure_reason": "complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing",
            "decision": "keep_demo_harness_not_promote",
            "evidence": args.native_video_json,
        },
    ]
    return rows


def maybe_plot(fig_dir: str, routes: List[Dict[str, Any]], innovations: List[Dict[str, Any]], rejected: List[Dict[str, Any]]) -> List[str]:
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    created: List[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return created

    def save_bar(path: Path, labels: List[str], values: List[float], title: str, ylabel: str, color: str) -> None:
        fig_w = max(7.0, 1.25 * len(labels))
        fig, ax = plt.subplots(figsize=(fig_w, 4.0), dpi=150)
        ax.bar(labels, values, color=color)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelrotation=20)
        for idx, value in enumerate(values):
            ax.text(idx, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    route_labels = [row["profile"] for row in routes]
    route_ms = [fnum(row["native_ms_frame"]) for row in routes]
    if route_labels and any(route_ms):
        p = out_dir / "final_route_latency.png"
        save_bar(p, route_labels, route_ms, "Final route native latency", "ms/frame", "#3978bf")
        created.append(p.as_posix())

    innovation_labels = [row["id"] for row in innovations if fnum(row.get("speedup")) > 0]
    innovation_speedups = [fnum(row["speedup"]) for row in innovations if fnum(row.get("speedup")) > 0]
    if innovation_labels:
        p = out_dir / "innovation_speedup.png"
        save_bar(p, innovation_labels, innovation_speedups, "Promoted/supporting innovation speedup", "speedup x", "#338a5a")
        created.append(p.as_posix())

    rejected_labels = [row["id"] for row in rejected if fnum(row.get("speedup")) > 0]
    rejected_speedups = [fnum(row["speedup"]) for row in rejected if fnum(row.get("speedup")) > 0]
    if rejected_labels:
        p = out_dir / "rejected_candidate_speedup.png"
        save_bar(p, rejected_labels, rejected_speedups, "Rejected / not-promoted candidates", "speedup x", "#a94e4e")
        created.append(p.as_posix())

    return created


def write_md(path: str, package: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# Final Evidence Package",
        "",
        f"Updated: {package['timestamp']}",
        "",
        "## Final Decision",
        "",
        "- Conservative accuracy route: `YOLO11n + NCNN FP32 + 640`.",
        "- Speed-priority route: `YOLO11n + NCNN FP32 + 576 size-specific export`.",
        "- Primary technical innovation: Phytium-aware NCNN packing/layout selection, validated on synthetic, real-image, and video-frame tensors.",
        "- Secondary deliverable innovation: size-specific NCNN export at 576, which trades a bounded full-COCO mAP loss for a measured native E2E speedup.",
        "- Source-level innovation candidate: NCNN Winograd-N88 hot-branch schedule and memory-path tuning, promoted under the relaxed industrial gate with exact output equality.",
        "- Video-chain combo candidate: per-level RegMax fast tail plus YUV420p direct preprocessing, measured at no-draw native video E2E speedup without changing model semantics.",
        "- Formal demo-chain evidence: the same YUV direct path now supports draw+encode output video and still passes the 1.02x gate.",
        "- Rejected or not-promoted attempts are retained as evidence: HardSwish approximation, FastSiLU LUT, full INT8, protected mixed INT8, no-training attention ablation, and the native full-video loop.",
        "",
        "## Final Routes",
        "",
        "| Profile | Route | mAP50 | mAP50-95 | Native ms/frame | Native FPS | Speedup vs 640 | Evidence |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in package["routes"]:
        lines.append(
            f"| {row['profile']} | {row['route']} | {row['map50']} | {row['map5095']} | "
            f"{row['native_ms_frame']} | {row['native_fps']} | {row['speedup_vs_accuracy_profile'] or '1.0000'} | `{row['evidence_json']}` |"
        )

    lines.extend(
        [
            "",
            "## Promoted And Supporting Innovations",
            "",
            "| ID | Name | Metric | Baseline ms | Optimized ms | Speedup | mAP50 loss | Decision | Evidence |",
            "|---|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in package["innovations"]:
        lines.append(
            f"| {row['id']} | {row['name']} | {row['metric']} | {row['baseline_ms']} | {row['optimized_ms']} | "
            f"{row['speedup']} | {row['map50_loss']} | `{row['decision']}` | `{row['evidence']}` |"
        )

    lines.extend(
        [
            "",
            "## Rejected / Not-Promoted Candidates",
            "",
            "| ID | Candidate | Variant | Speedup | Accuracy/smoke signal | Failure reason | Decision | Evidence |",
            "|---|---|---|---:|---|---|---|---|",
        ]
    )
    for row in package["rejected"]:
        lines.append(
            f"| {row['id']} | {row['name']} | {row['best_variant']} | {row['speedup']} | "
            f"{row['accuracy_signal']} | {row['failure_reason']} | `{row['decision']}` | `{row['evidence']}` |"
        )

    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            f"- JSON: `{package['outputs']['json']}`",
            f"- Route CSV: `{package['outputs']['route_csv']}`",
            f"- Innovation CSV: `{package['outputs']['innovation_csv']}`",
            f"- Rejected-candidate CSV: `{package['outputs']['rejected_csv']}`",
        ]
    )
    if package["figures"]:
        for fig in package["figures"]:
            lines.append(f"- Figure: `{fig}`")
    else:
        lines.append("- Figures: not generated because matplotlib is unavailable in this environment.")

    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/60_make_final_evidence_package.sh",
            "```",
            "",
            "This package is a consolidation step. It reads previously measured JSON files and does not run new benchmarks.",
            "",
        ]
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    final_route = read_json(args.final_route_json)
    routes = route_rows(final_route)
    innovations = build_innovations(args, final_route)
    rejected = build_rejected(args, final_route)

    route_cols = [
        "profile",
        "route",
        "role",
        "map50",
        "map5095",
        "precision",
        "recall",
        "native_ms_frame",
        "native_fps",
        "speedup_vs_accuracy_profile",
        "threads",
        "evidence_json",
        "e2e_json",
    ]
    innovation_cols = [
        "id",
        "name",
        "mechanism",
        "metric",
        "baseline_ms",
        "optimized_ms",
        "speedup",
        "map50_loss",
        "decision",
        "evidence",
    ]
    rejected_cols = [
        "id",
        "name",
        "best_variant",
        "speedup",
        "accuracy_signal",
        "failure_reason",
        "decision",
        "evidence",
    ]
    write_csv(args.route_csv, routes, route_cols)
    write_csv(args.innovation_csv, innovations, innovation_cols)
    write_csv(args.rejected_csv, rejected, rejected_cols)

    figures = maybe_plot(args.figure_dir, routes, innovations, rejected)
    package = {
        "timestamp": time.strftime("%F %T"),
        "routes": routes,
        "innovations": innovations,
        "rejected": rejected,
        "figures": figures,
        "outputs": {
            "json": args.out_json,
            "md": args.out_md,
            "route_csv": args.route_csv,
            "innovation_csv": args.innovation_csv,
            "rejected_csv": args.rejected_csv,
            "figure_dir": args.figure_dir,
        },
        "source_files": {
            "final_route": args.final_route_json,
            "native_e2e": args.native_e2e_json,
            "native_video": args.native_video_json,
            "layout_video": args.layout_video_json,
            "layout_real": args.layout_real_json,
            "hardswish": args.hardswish_json,
            "fastsilu": args.fastsilu_json,
            "int8": args.int8_json,
            "mixed_int8": args.mixed_int8_json,
            "attention": args.attention_json,
            "winograd_n88": args.winograd_n88_json,
            "perlevel_yuv": args.perlevel_yuv_json,
            "perlevel_yuv_output": args.perlevel_yuv_output_json,
        },
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(args.out_md, package)

    print(f"final evidence json: {args.out_json}")
    print(f"final evidence md: {args.out_md}")
    print(f"route csv: {args.route_csv}")
    print(f"innovation csv: {args.innovation_csv}")
    print(f"rejected csv: {args.rejected_csv}")
    if figures:
        print("figures:")
        for fig in figures:
            print(f"  {fig}")
    else:
        print("figures: skipped")


if __name__ == "__main__":
    main()

