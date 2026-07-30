#!/usr/bin/env python3
"""Summarize the registered five-route complete-video experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import statistics
import time
from typing import Any, Dict, List, Sequence


ROUTES = [
    "pytorch_original",
    "ort_original",
    "ncnn_stock_default",
    "ncnn_preliminary_final",
    "halo_hc_cv44_final",
]
SCENES = ["hanoi_traffic", "north_beach_roundabout", "slovenska_street"]
LABELS = {
    "pytorch_original": "PyTorch 原始 YOLO11n",
    "ort_original": "ONNX Runtime 原始 YOLO11n",
    "ncnn_stock_default": "原始 YOLO11n + stock NCNN 默认部署",
    "ncnn_preliminary_final": "初赛最终 NCNN",
    "halo_hc_cv44_final": "当前最终 HC-CV44",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--video-out", required=True)
    return parser.parse_args()


def read_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def cv_percent(values: Sequence[float]) -> float:
    if len(values) < 2 or mean(values) == 0.0:
        return 0.0
    return statistics.stdev(values) / mean(values) * 100.0


def tvalue(report: Dict[str, Any], component: str, field: str = "mean_ms") -> float:
    return float(report.get("timing", {}).get(component, {}).get(field, 0.0) or 0.0)


def normalize_run(
    report: Dict[str, Any],
    probe: Dict[str, Any],
    wall: Dict[str, Any],
    source_frames: int,
    output_video: pathlib.Path,
    raw_path: pathlib.Path,
    restart: int,
) -> Dict[str, Any]:
    inference_ms = tvalue(report, "inference")
    postprocess_ms = tvalue(report, "postprocess")
    model_post_ms = tvalue(report, "model_post") or (inference_ms + postprocess_ms)
    stream = probe.get("streams", [{}])[0]
    output_frames = int(stream.get("nb_read_frames") or 0)
    frames = int(report.get("frames", 0) or 0)
    reader_status = int(report.get("reader_status", 0) or 0)
    writer_status = int(report.get("writer_status", 0) or 0)
    effective = {
        "threads": report.get("threads"),
        "preprocess_threads": report.get("preprocess_threads"),
        "packing": report.get("packing"),
        "precision": report.get("precision", report.get("engine")),
        "video_reader": report.get("video_reader"),
        "preprocess_variant": report.get("preprocess_variant", report.get("component_contract", {}).get("preprocess")),
        "ncnn_options": report.get("ncnn_options"),
        "environment": report.get("environment"),
    }
    return {
        "restart": restart,
        "raw_path": str(raw_path),
        "raw_sha256": sha256(raw_path),
        "output_video": str(output_video),
        "output_sha256": sha256(output_video),
        "frames": frames,
        "output_frames": output_frames,
        "source_frames": source_frames,
        "reader_status": reader_status,
        "writer_status": writer_status,
        "complete": frames == source_frames == output_frames and reader_status == 0 and writer_status == 0,
        "read_ms": tvalue(report, "read"),
        "preprocess_ms": tvalue(report, "preprocess"),
        "inference_ms": inference_ms,
        "inference_p50_ms": tvalue(report, "inference", "p50_ms"),
        "inference_p95_ms": tvalue(report, "inference", "p95_ms"),
        "decode_ms": tvalue(report, "decode"),
        "nms_ms": tvalue(report, "nms"),
        "postprocess_ms": postprocess_ms,
        "model_post_ms": model_post_ms,
        "core_ms": tvalue(report, "core") or (tvalue(report, "preprocess") + model_post_ms),
        "draw_ms": tvalue(report, "draw"),
        "encode_ms": tvalue(report, "encode"),
        "complete_ms": tvalue(report, "total"),
        "complete_p50_ms": tvalue(report, "total", "p50_ms"),
        "complete_p95_ms": tvalue(report, "total", "p95_ms"),
        "wall_ms": float(wall.get("wall_ms_including_startup_warmup_finalize", 0.0) or 0.0),
        "mean_candidates": float(report.get("mean_candidates", 0.0) or 0.0),
        "mean_kept": float(report.get("mean_kept", 0.0) or 0.0),
        "effective_configuration": effective,
    }


def aggregate_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    aggregate: Dict[str, Any] = {"runs": list(runs)}
    metric_names = [
        "read_ms",
        "preprocess_ms",
        "inference_ms",
        "inference_p50_ms",
        "inference_p95_ms",
        "decode_ms",
        "nms_ms",
        "postprocess_ms",
        "model_post_ms",
        "core_ms",
        "draw_ms",
        "encode_ms",
        "complete_ms",
        "complete_p50_ms",
        "complete_p95_ms",
        "wall_ms",
        "mean_candidates",
        "mean_kept",
    ]
    for metric in metric_names:
        aggregate[metric] = mean([float(run[metric]) for run in runs])
    aggregate["inference_restart_cv_percent"] = cv_percent([float(run["inference_ms"]) for run in runs])
    aggregate["model_post_restart_cv_percent"] = cv_percent([float(run["model_post_ms"]) for run in runs])
    aggregate["complete_restart_cv_percent"] = cv_percent([float(run["complete_ms"]) for run in runs])
    aggregate["all_complete"] = all(bool(run["complete"]) for run in runs)
    aggregate["effective_configurations"] = [run["effective_configuration"] for run in runs]
    return aggregate


def weighted_scene_metric(scene_rows: Sequence[Dict[str, Any]], metric: str) -> float:
    total_frames = sum(int(row["source_frames"]) for row in scene_rows)
    if not total_frames:
        return 0.0
    return sum(float(row[metric]) * int(row["source_frames"]) for row in scene_rows) / total_frames


def reduction(control: float, candidate: float) -> Dict[str, float]:
    return {
        "control_ms": control,
        "candidate_ms": candidate,
        "saving_ms": control - candidate,
        "speedup": control / candidate if candidate else 0.0,
        "reduction_percent": (control - candidate) / control * 100.0 if control else 0.0,
    }


def main() -> None:
    args = parse_args()
    out = pathlib.Path(args.out)
    video_out = pathlib.Path(args.video_out)
    protocol = read_json(out / "protocol.preregistered.json")

    scene_reports: List[Dict[str, Any]] = []
    for scene in SCENES:
        source = read_json(out / "meta" / (scene + ".json"))
        source_frames = int(source["source_frames"])
        route_rows: Dict[str, Any] = {}
        for route in ROUTES:
            runs: List[Dict[str, Any]] = []
            for restart in (1, 2, 3):
                stem = "%s_%s_rep%d" % (scene, route, restart)
                raw_path = out / "raw" / (stem + ".json")
                probe_path = out / "raw" / (stem + ".ffprobe.json")
                wall_path = out / "raw" / (stem + ".wall.json")
                output_video = video_out / (stem + ".mp4")
                for required in (raw_path, probe_path, wall_path, output_video):
                    if not required.exists():
                        raise FileNotFoundError(str(required))
                runs.append(
                    normalize_run(
                        read_json(raw_path),
                        read_json(probe_path),
                        read_json(wall_path),
                        source_frames,
                        output_video,
                        raw_path,
                        restart,
                    )
                )
            route_rows[route] = aggregate_runs(runs)
        scene_reports.append({"scene": scene, "source": source, "routes": route_rows})

    overall: Dict[str, Any] = {}
    for route in ROUTES:
        per_scene: List[Dict[str, Any]] = []
        for scene in scene_reports:
            row = dict(scene["routes"][route])
            row["source_frames"] = int(scene["source"]["source_frames"])
            row["scene"] = scene["scene"]
            per_scene.append(row)
        entry: Dict[str, Any] = {"scenes": per_scene}
        for metric in (
            "read_ms",
            "preprocess_ms",
            "inference_ms",
            "inference_p50_ms",
            "inference_p95_ms",
            "decode_ms",
            "nms_ms",
            "postprocess_ms",
            "model_post_ms",
            "core_ms",
            "draw_ms",
            "encode_ms",
            "complete_ms",
            "complete_p50_ms",
            "complete_p95_ms",
            "wall_ms",
            "mean_candidates",
            "mean_kept",
        ):
            entry[metric] = weighted_scene_metric(per_scene, metric)
        entry["max_inference_restart_cv_percent"] = max(row["inference_restart_cv_percent"] for row in per_scene)
        entry["max_model_post_restart_cv_percent"] = max(row["model_post_restart_cv_percent"] for row in per_scene)
        entry["max_complete_restart_cv_percent"] = max(row["complete_restart_cv_percent"] for row in per_scene)
        entry["all_complete"] = all(bool(row["all_complete"]) for row in per_scene)
        overall[route] = entry

    for route in ROUTES:
        for metric in ("inference_ms", "model_post_ms", "complete_ms"):
            value = float(overall[route][metric])
            for baseline in ("pytorch_original", "ort_original", "ncnn_stock_default", "ncnn_preliminary_final"):
                baseline_value = float(overall[baseline][metric])
                overall[route]["%s_speedup_vs_%s" % (metric, baseline)] = baseline_value / value if value else 0.0

    comparisons = {
        "stock_to_preliminary": {
            metric: reduction(float(overall["ncnn_stock_default"][metric]), float(overall["ncnn_preliminary_final"][metric]))
            for metric in ("inference_ms", "model_post_ms", "complete_ms")
        },
        "preliminary_to_final": {
            metric: reduction(float(overall["ncnn_preliminary_final"][metric]), float(overall["halo_hc_cv44_final"][metric]))
            for metric in ("inference_ms", "model_post_ms", "complete_ms")
        },
        "stock_to_final": {
            metric: reduction(float(overall["ncnn_stock_default"][metric]), float(overall["halo_hc_cv44_final"][metric]))
            for metric in ("inference_ms", "model_post_ms", "complete_ms")
        },
        "pytorch_to_final": {
            metric: reduction(float(overall["pytorch_original"][metric]), float(overall["halo_hc_cv44_final"][metric]))
            for metric in ("inference_ms", "model_post_ms", "complete_ms")
        },
        "ort_to_final": {
            metric: reduction(float(overall["ort_original"][metric]), float(overall["halo_hc_cv44_final"][metric]))
            for metric in ("inference_ms", "model_post_ms", "complete_ms")
        },
    }

    cv_limit = float(protocol["validation_gates"]["maximum_scene_route_restart_cv_percent"])
    gates = {
        "three_restarts_per_scene_route": all(
            len(scene["routes"][route]["runs"]) == 3 for scene in scene_reports for route in ROUTES
        ),
        "all_source_and_output_frames_complete": all(overall[route]["all_complete"] for route in ROUTES),
        "inference_restart_cv_within_limit": all(
            overall[route]["max_inference_restart_cv_percent"] <= cv_limit for route in ROUTES
        ),
        "model_post_restart_cv_within_limit": all(
            overall[route]["max_model_post_restart_cv_percent"] <= cv_limit for route in ROUTES
        ),
        "complete_restart_cv_within_limit": all(
            overall[route]["max_complete_restart_cv_percent"] <= cv_limit for route in ROUTES
        ),
    }
    report = {
        "schema_version": 1,
        "timestamp": time.strftime("%FT%T%z"),
        "experiment_id": protocol["experiment_id"],
        "status": "PASS" if all(gates.values()) else "HOLD",
        "protocol_sha256": sha256(out / "protocol.preregistered.json"),
        "protocol": protocol,
        "scene_results": scene_reports,
        "overall_weighted_by_source_frames": overall,
        "comparisons": comparisons,
        "gates": gates,
        "interpretation": {
            "primary_rule": "Use only values in this report for new speedups; historical headline values remain context.",
            "stock_to_preliminary": "same original YOLO11n graph and weights; runtime/system deployment increment",
            "preliminary_to_final": "composite model/tail/precision/data-path/system/runtime endpoint",
            "accuracy": "Current final accuracy is the separately validated and user-accepted 0.377211065 mAP50-95.",
        },
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = out / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "route",
            "label",
            "backend_forward_ms",
            "model_plus_post_ms",
            "complete_video_ms",
            "complete_video_fps",
            "forward_speedup_vs_pytorch",
            "forward_speedup_vs_ort",
            "forward_speedup_vs_stock",
            "forward_speedup_vs_preliminary",
            "max_forward_cv_percent",
            "max_complete_cv_percent",
            "all_frames_complete",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for route in ROUTES:
            row = overall[route]
            writer.writerow(
                {
                    "route": route,
                    "label": LABELS[route],
                    "backend_forward_ms": "%.9f" % row["inference_ms"],
                    "model_plus_post_ms": "%.9f" % row["model_post_ms"],
                    "complete_video_ms": "%.9f" % row["complete_ms"],
                    "complete_video_fps": "%.9f" % (1000.0 / row["complete_ms"]),
                    "forward_speedup_vs_pytorch": "%.9f" % row["inference_ms_speedup_vs_pytorch_original"],
                    "forward_speedup_vs_ort": "%.9f" % row["inference_ms_speedup_vs_ort_original"],
                    "forward_speedup_vs_stock": "%.9f" % row["inference_ms_speedup_vs_ncnn_stock_default"],
                    "forward_speedup_vs_preliminary": "%.9f" % row["inference_ms_speedup_vs_ncnn_preliminary_final"],
                    "max_forward_cv_percent": "%.6f" % row["max_inference_restart_cv_percent"],
                    "max_complete_cv_percent": "%.6f" % row["max_complete_restart_cv_percent"],
                    "all_frames_complete": row["all_complete"],
                }
            )

    markdown: List[str] = [
        "# 五路线统一输入/样本复测",
        "",
        "状态：**%s**" % report["status"],
        "",
        "输入固定为 HC-CV44 最终路线的三段公开视频全帧：每条路线每次重启 4299 帧，三次独立进程。线程与绑核若属于路线本身的系统优化则保留，并已写入原始 JSON。",
        "",
        "## 统一结果",
        "",
        "| 路线 | 后端前向 ms | 前向+检测后处理 ms | 完整视频链路 ms | FPS | 相对 stock 前向 | 相对初赛前向 | 最大前向 CV | 完整性 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for route in ROUTES:
        row = overall[route]
        markdown.append(
            "| %s | %.3f | %.3f | %.3f | %.2f | %.4fx | %.4fx | %.2f%% | %s |"
            % (
                LABELS[route],
                row["inference_ms"],
                row["model_post_ms"],
                row["complete_ms"],
                1000.0 / row["complete_ms"],
                row["inference_ms_speedup_vs_ncnn_stock_default"],
                row["inference_ms_speedup_vs_ncnn_preliminary_final"],
                row["max_inference_restart_cv_percent"],
                "PASS" if row["all_complete"] else "FAIL",
            )
        )

    markdown.extend(["", "## 可合法归因的增量", ""])
    for key, title in (
        ("stock_to_preliminary", "stock NCNN → 初赛最终（同原始图/权重）"),
        ("preliminary_to_final", "初赛最终 → 当前最终（复合升级）"),
        ("stock_to_final", "stock NCNN → 当前最终（最终复合端点）"),
        ("ort_to_final", "ORT → 当前最终（跨框架/模型背景）"),
        ("pytorch_to_final", "PyTorch → 当前最终（整体部署背景）"),
    ):
        metric = comparisons[key]["inference_ms"]
        markdown.append(
            "- %s：%.3f → %.3f ms，%.4fx，降低 %.3f%%。"
            % (title, metric["control_ms"], metric["candidate_ms"], metric["speedup"], metric["reduction_percent"])
        )
    markdown.extend(
        [
            "",
            "## 口径边界",
            "",
            "- 后端前向与历史 HC-CV44 的 26.6732 ms 属于同一概念边界，但本表只使用本轮新测值计算加速比。",
            "- 完整视频链路包含读取、路线原生预处理、模型、后处理、绘制和编码管道写入；不含启动、预热与编码器收尾。",
            "- stock→初赛是在同一模型上的运行库/部署增量；初赛→当前最终及 stock→当前最终均为复合收益，不能全部归因给卷积。",
            "- 精度不由此次速度实验替代；当前最终精度沿用已验证且已接受的 0.377211065 mAP50-95。",
            "",
            "## 质量门禁",
            "",
        ]
    )
    for gate, passed in gates.items():
        markdown.append("- %s: **%s**" % (gate, "PASS" if passed else "FAIL"))
    (out / "report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "gates": gates, "summary_csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
