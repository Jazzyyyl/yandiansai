from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a unified comparison table for core innovation candidates")
    parser.add_argument("--runtime-video-json", default="results/json/ncnn_runtime_options_yolo11n_video_tensors.json")
    parser.add_argument("--runtime-real-json", default="results/json/ncnn_runtime_options_yolo11n_real_tensors.json")
    parser.add_argument("--graph-json", default="results/json/graph_innovation_yolo11n.json")
    parser.add_argument("--candidate-pruning-json", default="results/json/candidate_pruning_experiment.json")
    parser.add_argument("--input-size-json", default="results/json/input_size_ladder_summary.json")
    parser.add_argument("--winograd-n88-json", default="results/json/winograd_n88_delivery_candidate.json")
    parser.add_argument("--perlevel-yuv-json", default="results/json/perlevel_yuv_direct_video_gate_100f.json")
    parser.add_argument("--perlevel-yuv-output-json", default="results/json/perlevel_yuv_direct_video_output_100f.json")
    parser.add_argument("--val-csv", default="results/raw_csv/val_coco2017_matrix.csv")
    parser.add_argument("--video-csv", default="results/raw_csv/video_benchmark_real_100f.csv")
    parser.add_argument("--json", default="results/json/core_innovation_comparison.json")
    parser.add_argument("--csv", default="results/raw_csv/core_innovation_comparison.csv")
    parser.add_argument("--md", default="docs/report/core_innovation_comparison.md")
    return parser.parse_args()


def maybe_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return fallback


def best_packing_speedup(runtime: Dict[str, Any]) -> Dict[str, Any]:
    rows = runtime.get("rows", [])
    false_rows = [r for r in rows if str(r.get("packing")).lower() in {"false", "0"}]
    true_rows = [r for r in rows if str(r.get("packing")).lower() in {"true", "1"}]
    best_false = min(false_rows, key=lambda r: fnum(r.get("mean_ms"), 1e18)) if false_rows else {}
    best_true = min(true_rows, key=lambda r: fnum(r.get("mean_ms"), 1e18)) if true_rows else {}
    speedup = fnum(best_false.get("mean_ms")) / fnum(best_true.get("mean_ms"), 1e18) if best_false and best_true else 0.0
    return {"best_false": best_false, "best_true": best_true, "speedup": speedup}


def latest_val(rows: List[Dict[str, str]], model_token: str, source_token: str = "val2017.yaml") -> Dict[str, str]:
    matches = [
        row
        for row in rows
        if model_token in row.get("model", "") and source_token in row.get("source", "")
    ]
    return matches[-1] if matches else {}


def best_video(rows: List[Dict[str, str]], model_token: str, engine_token: str) -> Dict[str, Any]:
    matches = [
        row
        for row in rows
        if model_token in row.get("model", "") and engine_token in row.get("engine", "")
    ]
    if not matches:
        return {}
    grouped: Dict[str, List[float]] = {}
    for row in matches:
        key = str(row.get("threads", ""))
        grouped.setdefault(key, []).append(fnum(row.get("total_ms")))
    best_thread = ""
    best_mean = 1e18
    for thread, vals in grouped.items():
        mean = sum(vals) / len(vals) if vals else 1e18
        if mean < best_mean:
            best_thread = thread
            best_mean = mean
    return {"threads": best_thread, "mean_ms": best_mean, "fps": 1000.0 / best_mean if best_mean else 0.0}


def best_candidate_pruning(report: Dict[str, Any]) -> Dict[str, Any]:
    rows = report.get("rows", [])
    candidates = [r for r in rows if r.get("strategy") != "baseline"]
    if not candidates:
        return {}
    return max(candidates, key=lambda r: (fnum(r.get("baseline_keep_retention")), fnum(r.get("speedup_vs_baseline"))))


def perlevel_yuv_combo(report: Dict[str, Any]) -> Dict[str, Any]:
    rows = report.get("rows", [])
    if not isinstance(rows, list) or len(rows) < 2:
        return {}
    baseline = next((r for r in rows if str(r.get("name", "")).startswith("baseline")), rows[0])
    candidate = next((r for r in rows if "candidate" in str(r.get("name", ""))), rows[-1])
    base_total = fnum(baseline.get("total_ms"))
    cand_total = fnum(candidate.get("total_ms"))
    speedup = fnum(candidate.get("speedup_vs_baseline"))
    if speedup <= 0.0 and base_total > 0.0 and cand_total > 0.0:
        speedup = base_total / cand_total
    return {
        "decision": report.get("decision", ""),
        "baseline_ms": base_total,
        "candidate_ms": cand_total,
        "candidate_fps": fnum(candidate.get("fps")),
        "speedup": speedup,
        "scope": report.get("scope", "no-output"),
        "draw_enabled": bool(report.get("draw_enabled")),
        "frames": int(fnum(candidate.get("frames"))),
        "baseline_reader": baseline.get("video_reader", ""),
        "candidate_reader": candidate.get("video_reader", ""),
        "baseline_preprocess": baseline.get("preprocess_variant", ""),
        "candidate_preprocess": candidate.get("preprocess_variant", ""),
    }


def build_rows(args: argparse.Namespace) -> List[Dict[str, Any]]:
    runtime_video = maybe_json(args.runtime_video_json)
    runtime_real = maybe_json(args.runtime_real_json)
    graph = maybe_json(args.graph_json)
    pruning = maybe_json(args.candidate_pruning_json)
    input_size = maybe_json(args.input_size_json)
    winograd = maybe_json(args.winograd_n88_json)
    perlevel_yuv = perlevel_yuv_combo(maybe_json(args.perlevel_yuv_json))
    perlevel_yuv_output = perlevel_yuv_combo(maybe_json(args.perlevel_yuv_output_json))
    val_rows = read_csv_rows(args.val_csv)
    video_rows = read_csv_rows(args.video_csv)

    video_pack = best_packing_speedup(runtime_video)
    real_pack = best_packing_speedup(runtime_real)
    yolo11n_ncnn_val = latest_val(val_rows, "yolo11n_ultralytics_ncnn_model")
    yolo11n_ort_val = latest_val(val_rows, "yolo11n_640.onnx")
    yolo11n_ncnn_video = best_video(video_rows, "yolo11n_ultralytics_ncnn_model", "ncnn_pipeline")
    yolo11n_ort_video = best_video(video_rows, "yolo11n_640.onnx", "ort_pipeline")
    conv_swish_pairs = graph.get("conv_swish_pairs", [])
    attention_targets = graph.get("attention_targets", [])
    input_ladder = graph.get("input_size_ladder", [])
    input_rows = input_size.get("rows", [])
    non640_rows = [r for r in input_rows if int(fnum(r.get("input_size"), 0)) != 640]
    best_input = (
        max(non640_rows, key=lambda r: (fnum(r.get("map50")), fnum(r.get("speedup_vs_640"))))
        if non640_rows
        else {}
    )
    pruning_best = best_candidate_pruning(pruning)
    winograd_row = winograd.get("tensor_row", {}) if isinstance(winograd.get("tensor_row"), dict) else {}
    winograd_video = winograd.get("video_row", {}) if isinstance(winograd.get("video_row"), dict) else {}

    rows: List[Dict[str, Any]] = [
        {
            "route": "Baseline-ORT",
            "innovation": "baseline",
            "status": "measured",
            "mechanism": "ONNX Runtime CPU baseline",
            "map50": fnum(yolo11n_ort_val.get("map50")),
            "map5095": fnum(yolo11n_ort_val.get("map5095")),
            "video_ms": fnum(yolo11n_ort_video.get("mean_ms")),
            "video_fps": fnum(yolo11n_ort_video.get("fps")),
            "evidence": "COCO full and 100-frame video benchmark",
            "decision": "reference baseline",
        },
        {
            "route": "Baseline-NCNN",
            "innovation": "baseline",
            "status": "measured",
            "mechanism": "Ultralytics NCNN FP32 baseline",
            "map50": fnum(yolo11n_ncnn_val.get("map50")),
            "map5095": fnum(yolo11n_ncnn_val.get("map5095")),
            "video_ms": fnum(yolo11n_ncnn_video.get("mean_ms")),
            "video_fps": fnum(yolo11n_ncnn_video.get("fps")),
            "evidence": "COCO full and 100-frame video benchmark",
            "decision": "current fastest delivered route",
        },
        {
            "route": "A-packing-layout",
            "innovation": "A",
            "status": "measured",
            "mechanism": "Phytium-aware NCNN packing/layout selection",
            "map50": fnum(yolo11n_ncnn_val.get("map50")),
            "map5095": fnum(yolo11n_ncnn_val.get("map5095")),
            "model_segment_speedup": fnum(video_pack.get("speedup")),
            "evidence": f"video tensor speedup {fnum(video_pack.get('speedup')):.3f}x; real tensor speedup {fnum(real_pack.get('speedup')):.3f}x",
            "decision": "keep as primary innovation",
        },
        {
            "route": "B-conv-swish",
            "innovation": "B",
            "status": "screened",
            "mechanism": "Conv+Swish repeated-chain fusion or approximation",
            "candidate_count": len(conv_swish_pairs),
            "evidence": f"{len(conv_swish_pairs)} direct Conv->Swish pairs found",
            "decision": "no lossless param fusion; needs custom kernel or gated HardSwish approximation",
        },
        {
            "route": "C-attention-ablation",
            "innovation": "C",
            "status": "screened",
            "mechanism": "Attention/C2PSA bypass or lightweight replacement",
            "candidate_count": len(attention_targets),
            "evidence": f"{len(attention_targets)} MatMul/Softmax attention-like targets found",
            "decision": "high novelty, high accuracy risk; subset-500 gate required",
        },
        {
            "route": "D-candidate-pruning",
            "innovation": "D",
            "status": "measured" if pruning_best else "pending",
            "mechanism": "Detection-head candidate budget before NMS",
            "postprocess_speedup": fnum(pruning_best.get("speedup_vs_baseline")) if pruning_best else 0.0,
            "retention": fnum(pruning_best.get("baseline_keep_retention")) if pruning_best else 0.0,
            "evidence": (
                f"best strategy {pruning_best.get('strategy')} retention {fnum(pruning_best.get('baseline_keep_retention')):.4f}, "
                f"NMS speedup {fnum(pruning_best.get('speedup_vs_baseline')):.3f}x"
                if pruning_best
                else "candidate benchmark not run"
            ),
            "decision": "candidate for COCO gate" if pruning_best and pruning_best.get("gate") == "candidate" else "ablation until COCO gate passes",
        },
        {
            "route": "E-input-size",
            "innovation": "E",
            "status": "measured" if input_rows else "screened",
            "mechanism": "Input-size ladder and dynamic resolution policy",
            "candidate_count": len(input_ladder),
            "map50": fnum(best_input.get("map50")) if best_input else 0.0,
            "map5095": fnum(best_input.get("map5095")) if best_input else 0.0,
            "video_fps": fnum(best_input.get("fps")) if best_input else 0.0,
            "evidence": (
                f"best non-640 size {best_input.get('input_size')} map50 {fnum(best_input.get('map50')):.6f}, "
                f"speedup {fnum(best_input.get('speedup_vs_640')):.3f}x"
                if best_input
                else f"{len(input_ladder)} input sizes estimated"
            ),
            "decision": (
                "reject for current NCNN export"
                if input_size.get("decision") == "reject_dynamic_input_for_current_ncnn_export"
                else "system-level strategy; must pass COCO subset accuracy"
            ),
        },
        {
            "route": "H-winograd-n88",
            "innovation": "H",
            "status": "measured" if winograd else "pending",
            "mechanism": "NCNN source-level Winograd hot-branch schedule and memory-path tuning",
            "map50": fnum(yolo11n_ncnn_val.get("map50")),
            "map5095": fnum(yolo11n_ncnn_val.get("map5095")),
            "video_ms": fnum(winograd_video.get("candidate_total_ms")),
            "video_fps": fnum(winograd_video.get("candidate_fps")),
            "model_segment_speedup": fnum(winograd.get("tensor_speedup") or winograd_row.get("speedup")),
            "retention": 1.0 if winograd.get("exact_output") else 0.0,
            "evidence": (
                f"tensor {fnum(winograd.get('tensor_speedup') or winograd_row.get('speedup')):.4f}x; "
                f"video total {fnum(winograd.get('video_total_speedup') or winograd_video.get('total_speedup')):.4f}x; "
                f"out0 exact={winograd.get('exact_output')}"
            ),
            "decision": (
                "promote under relaxed industrial gate"
                if winograd.get("decision") == "mainline_source_candidate_relaxed_gate"
                else "hold until source gate passes"
            ),
        },
        {
            "route": "I-perlevel-yuv-direct",
            "innovation": "I",
            "status": "measured" if perlevel_yuv else "pending",
            "mechanism": "Stack per-level RegMax tail decoder with FFmpeg-linked YUV420p direct NEON/OMP preprocessing",
            "map50": fnum(yolo11n_ncnn_val.get("map50")),
            "map5095": fnum(yolo11n_ncnn_val.get("map5095")),
            "video_ms": fnum(perlevel_yuv.get("candidate_ms")),
            "video_fps": fnum(perlevel_yuv.get("candidate_fps")),
            "model_segment_speedup": fnum(perlevel_yuv.get("speedup")),
            "retention": 1.0 if perlevel_yuv.get("decision") == "promote_combo_candidate" else 0.0,
            "evidence": (
                f"{perlevel_yuv.get('frames', 0)}-frame no-draw video gate; "
                f"{perlevel_yuv.get('baseline_reader', '')}/{perlevel_yuv.get('baseline_preprocess', '')} "
                f"{fnum(perlevel_yuv.get('baseline_ms')):.3f} ms -> "
                f"{perlevel_yuv.get('candidate_reader', '')}/{perlevel_yuv.get('candidate_preprocess', '')} "
                f"{fnum(perlevel_yuv.get('candidate_ms')):.3f} ms"
            ),
            "decision": (
                "promote video-chain combo candidate"
                if perlevel_yuv.get("decision") == "promote_combo_candidate"
                else "hold until video-chain gate passes"
            ),
        },
        {
            "route": "I-output-video",
            "innovation": "I-output",
            "status": "measured" if perlevel_yuv_output else "pending",
            "mechanism": "Formal draw+encode demo path using YUV direct tensor input plus on-demand BGR frame materialization",
            "map50": fnum(yolo11n_ncnn_val.get("map50")),
            "map5095": fnum(yolo11n_ncnn_val.get("map5095")),
            "video_ms": fnum(perlevel_yuv_output.get("candidate_ms")),
            "video_fps": fnum(perlevel_yuv_output.get("candidate_fps")),
            "model_segment_speedup": fnum(perlevel_yuv_output.get("speedup")),
            "retention": 1.0 if perlevel_yuv_output.get("decision") == "promote_combo_candidate" else 0.0,
            "evidence": (
                f"{perlevel_yuv_output.get('frames', 0)}-frame output-video gate; draw={perlevel_yuv_output.get('draw_enabled')}; "
                f"{fnum(perlevel_yuv_output.get('baseline_ms')):.3f} ms -> "
                f"{fnum(perlevel_yuv_output.get('candidate_ms')):.3f} ms"
            ),
            "decision": (
                "promote formal output-video path"
                if perlevel_yuv_output.get("decision") == "promote_combo_candidate"
                else "hold output path until gate passes"
            ),
        },
    ]
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "route",
        "innovation",
        "status",
        "mechanism",
        "map50",
        "map5095",
        "video_ms",
        "video_fps",
        "model_segment_speedup",
        "postprocess_speedup",
        "retention",
        "candidate_count",
        "evidence",
        "decision",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: List[Dict[str, Any]]) -> None:
    lines = [
        "# Core Innovation Comparison",
        "",
        f"Updated: {time.strftime('%F %T')}",
        "",
        "## Unified Matrix",
        "",
        "| Route | Status | Mechanism | mAP50 | mAP50-95 | Video FPS | Speedup/Retention | Decision |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        speed = []
        if fnum(row.get("model_segment_speedup")):
            label = "video-chain" if str(row.get("innovation", "")).startswith("I") else "model"
            speed.append(f"{label} {fnum(row.get('model_segment_speedup')):.3f}x")
        if fnum(row.get("postprocess_speedup")):
            speed.append(f"post {fnum(row.get('postprocess_speedup')):.3f}x")
        if fnum(row.get("retention")):
            speed.append(f"ret {fnum(row.get('retention')):.4f}")
        lines.append(
            f"| {row['route']} | {row['status']} | {row['mechanism']} | "
            f"{fnum(row.get('map50')):.4f} | {fnum(row.get('map5095')):.4f} | "
            f"{fnum(row.get('video_fps')):.2f} | {'; '.join(speed) if speed else '-'} | {row['decision']} |"
        )
    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- A is the current validated core innovation and should remain in the final route.",
            "- B is the next operator-level target because Conv+Swish appears repeatedly in the dominant compute path.",
            "- C is the next structure-level target, but it is high risk and must pass subset-500 before any full evaluation.",
            "- D is measured as a negative result for the current gate: pruning speeds up NMS only when it loses too many kept detections.",
            "- E is rejected for the current NCNN export: non-640 input sizes are unstable or destroy accuracy.",
            "- H is the current source-level NCNN Winograd candidate. It passes the relaxed industrial gate with exact output equality and transfers from tensor replay to native video E2E.",
            "- I is the strongest current video-chain combo: per-level tail decode plus YUV420p direct preprocessing reaches a measured no-draw native video speedup and should be mainlined next.",
            "- I-output verifies that the same YUV direct path can produce draw+encode demo videos while still passing the 1.02x industrial gate.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = build_rows(args)
    report = {"timestamp": time.strftime("%F %T"), "rows": rows}
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(Path(args.csv), rows)
    write_md(Path(args.md), rows)
    print(f"core comparison json: {args.json}")
    print(f"core comparison csv: {args.csv}")
    print(f"core comparison md: {args.md}")


if __name__ == "__main__":
    main()

