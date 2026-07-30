#!/usr/bin/env python3
"""Summarize the frozen four-route tensor benchmark and HALO ablations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List


ROUTES = [
    "pytorch_original_yolo11n",
    "onnxruntime_original_yolo11n",
    "preliminary_final_ncnn",
    "halo_hc_cv44_final",
]
LABELS = {
    "pytorch_original_yolo11n": "PyTorch 原始 YOLO11n",
    "onnxruntime_original_yolo11n": "ONNX Runtime 原始 YOLO11n",
    "preliminary_final_ncnn": "初赛最终 NCNN",
    "halo_hc_cv44_final": "当前最终 HC-CV44",
}
FAMILY_LABELS = {
    "conv1": "Conv1 飞腾定向实现",
    "conv7": "Conv7 稀疏 padding 路径",
    "conv2": "Conv2 shape-first outlined 路径",
}


def read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def numeric_summary(values: Iterable[float]) -> Dict[str, float]:
    rows = [float(value) for value in values]
    if not rows:
        raise ValueError("cannot summarize an empty sequence")
    mean = statistics.mean(rows)
    std = statistics.stdev(rows) if len(rows) > 1 else 0.0
    return {
        "count": len(rows),
        "mean": mean,
        "median": statistics.median(rows),
        "minimum": min(rows),
        "maximum": max(rows),
        "std": std,
        "cv_percent": 100.0 * std / mean if mean else 0.0,
    }


def reduction(baseline: float, candidate: float) -> Dict[str, float]:
    return {
        "baseline_ms": baseline,
        "candidate_ms": candidate,
        "saving_ms": baseline - candidate,
        "reduction_percent": 100.0 * (baseline - candidate) / baseline,
        "speedup": baseline / candidate,
    }


def raw_timing(record: Dict[str, Any]) -> Dict[str, float]:
    if "engine" in record:
        timing = record["timing"]
        return {name: float(timing[name]) for name in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")}
    return {name: float(record[name]) for name in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")}


def write_csv(path: pathlib.Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-dir", required=True)
    args = parser.parse_args()
    formal = pathlib.Path(args.formal_dir).resolve()
    root = formal.parent
    smoke = root / "smoke"
    report_path = formal / "report.json"
    markdown_path = formal / "report.md"
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("refusing to overwrite formal report")

    protocol = load_json(formal / "protocol.preregistered.json")
    tensor_manifest = load_json(formal / "shared_tensor_96.manifest.json")
    main_index = read_csv(formal / "main_index.csv")
    if len(main_index) != 16 or any(int(row["exit_code"]) != 0 for row in main_index):
        raise RuntimeError("formal four-route index is incomplete")
    route_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in main_index:
        route = row["route"]
        if route not in ROUTES or "stock" in route.lower():
            raise RuntimeError("unexpected formal route: %s" % route)
        result = load_json(pathlib.Path(row["json_path"]))
        route_rows[route].append({"index": row, "result": result, "timing": raw_timing(result)})
    if set(route_rows) != set(ROUTES) or any(len(route_rows[route]) != 4 for route in ROUTES):
        raise RuntimeError("formal route/restart set does not match the frozen protocol")

    main_summary: Dict[str, Dict[str, Any]] = {}
    for route in ROUTES:
        rows = route_rows[route]
        means = [row["timing"]["mean_ms"] for row in rows]
        p50s = [row["timing"]["p50_ms"] for row in rows]
        p95s = [row["timing"]["p95_ms"] for row in rows]
        output_shapes = []
        first_hashes = []
        for row in rows:
            result = row["result"]
            if "engine" in result:
                output_shapes.append(result["first_output"]["shape"])
                first_hashes.append(result["first_output"]["sha256"])
            else:
                output_shapes.append(result["output_shape"])
        mean_stats = numeric_summary(means)
        main_summary[route] = {
            "label": LABELS[route],
            "restart_mean_ms": means,
            "primary_median_of_restart_means_ms": mean_stats["median"],
            "mean_of_restart_means_ms": mean_stats["mean"],
            "median_p50_ms": statistics.median(p50s),
            "median_p95_ms": statistics.median(p95s),
            "restart_cv_percent": mean_stats["cv_percent"],
            "output_shapes": output_shapes,
            "first_output_hashes": first_hashes,
            "first_output_hash_stable": len(set(first_hashes)) == 1 if first_hashes else None,
        }

    final_raw = main_summary["halo_hc_cv44_final"]["primary_median_of_restart_means_ms"]
    main_comparisons = {
        route: reduction(main_summary[route]["primary_median_of_restart_means_ms"], final_raw)
        for route in ROUTES[:-1]
    }

    semantic_rows = read_csv(formal / "semantic_index.csv")
    if len(semantic_rows) != 8:
        raise RuntimeError("semantic NCNN pair is incomplete")
    semantic_by_route: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in semantic_rows:
        semantic_by_route[row["route"]].append(row)
    if set(semantic_by_route) != {"preliminary_final_ncnn", "halo_hc_cv44_final"}:
        raise RuntimeError("semantic route set mismatch")
    semantic_summary: Dict[str, Dict[str, Any]] = {}
    for route, rows in semantic_by_route.items():
        if len(rows) != 4:
            raise RuntimeError("semantic restart count mismatch")
        semantic_summary[route] = {
            "label": LABELS[route],
            "inference_ms": numeric_summary(float(row["inference_ms"]) for row in rows),
            "decode_ms": numeric_summary(float(row["decode_ms"]) for row in rows),
            "nms_ms": numeric_summary(float(row["nms_ms"]) for row in rows),
            "semantic_core_ms": numeric_summary(float(row["semantic_core_ms"]) for row in rows),
        }
    semantic_comparison = reduction(
        semantic_summary["preliminary_final_ncnn"]["semantic_core_ms"]["median"],
        semantic_summary["halo_hc_cv44_final"]["semantic_core_ms"]["median"],
    )

    ablation_rows = read_csv(formal / "ablation_index.csv")
    if len(ablation_rows) != 36:
        raise RuntimeError("ablation row count mismatch")
    paired: Dict[str, Dict[int, Dict[str, Dict[str, str]]]] = defaultdict(lambda: defaultdict(dict))
    for row in ablation_rows:
        paired[row["family"]][int(row["restart"])][row["role"]] = row
    ablations: Dict[str, Dict[str, Any]] = {}
    contribution_rows: List[Dict[str, Any]] = []
    for family in ("conv1", "conv7", "conv2"):
        if set(paired[family]) != set(range(1, 7)):
            raise RuntimeError("missing paired restart for %s" % family)
        deltas: List[float] = []
        percentages: List[float] = []
        control_values: List[float] = []
        candidate_values: List[float] = []
        pair_rows = []
        for restart in range(1, 7):
            roles = paired[family][restart]
            if set(roles) != {"control", "candidate"}:
                raise RuntimeError("incomplete control/candidate pair")
            control = float(roles["control"]["mean_ms"])
            candidate = float(roles["candidate"]["mean_ms"])
            delta = control - candidate
            percent = 100.0 * delta / control
            control_values.append(control)
            candidate_values.append(candidate)
            deltas.append(delta)
            percentages.append(percent)
            pair_rows.append({"restart": restart, "control_ms": control, "candidate_ms": candidate, "saving_ms": delta, "saving_percent": percent})
        record = {
            "label": FAMILY_LABELS[family],
            "control_ms": numeric_summary(control_values),
            "candidate_ms": numeric_summary(candidate_values),
            "paired_saving_ms": numeric_summary(deltas),
            "paired_saving_percent": numeric_summary(percentages),
            "wins": sum(delta > 0 for delta in deltas),
            "pairs": pair_rows,
            "attribution": "single registered runtime change; graph, weights, input, threads, packing and output are fixed",
        }
        ablations[family] = record
        contribution_rows.append(
            {
                "optimization": FAMILY_LABELS[family],
                "scope": "isolated runtime A/B",
                "pairs": 6,
                "median_control_ms": record["control_ms"]["median"],
                "median_candidate_ms": record["candidate_ms"]["median"],
                "median_saving_ms": record["paired_saving_ms"]["median"],
                "median_saving_percent": record["paired_saving_percent"]["median"],
                "wins": record["wins"],
                "additive": "no",
            }
        )

    thread_rows = read_csv(formal / "thread_scaling_index.csv")
    if len(thread_rows) != 12:
        raise RuntimeError("thread scaling row count mismatch")
    thread_values: Dict[int, List[float]] = defaultdict(list)
    thread_p95: Dict[int, List[float]] = defaultdict(list)
    for row in thread_rows:
        thread = int(row["threads"])
        thread_values[thread].append(float(row["mean_ms"]))
        thread_p95[thread].append(float(row["p95_ms"]))
    if set(thread_values) != {1, 2, 4, 8} or any(len(values) != 3 for values in thread_values.values()):
        raise RuntimeError("thread scaling matrix mismatch")
    one_thread = statistics.median(thread_values[1])
    thread_summary: Dict[str, Dict[str, Any]] = {}
    for thread in (1, 2, 4, 8):
        timing = numeric_summary(thread_values[thread])
        speedup = one_thread / timing["median"]
        thread_summary[str(thread)] = {
            "timing_ms": timing,
            "median_p95_ms": statistics.median(thread_p95[thread]),
            "speedup_vs_1_thread": speedup,
            "parallel_efficiency_percent": 100.0 * speedup / thread,
        }

    equivalence = load_json(formal / "pytorch_ort_equivalence.json")
    runtime_correctness = load_json(formal / "internal_runtime_output_hashes.audit.json")
    smoke_status = read_csv(smoke / "config_smoke_r2_status.csv")
    smoke_compatibility = {row["configuration"]: {"exit_code": int(row["exit_code"]), "valid_json": row["valid_json"] == "1"} for row in smoke_status}
    packing_zero_error = (smoke / "config_packing0.json").stat().st_size == 0 and (smoke / "config_packing0.json").exists()
    fp16_off_error = (smoke / "config_fp16_options_off_r2.stderr.log").read_text(encoding="utf-8", errors="replace").strip()

    aggregate_equivalence = equivalence["aggregate"]
    gates = {
        "exactly_four_routes_no_stock": set(route_rows) == set(ROUTES) and all("stock" not in route for route in route_rows),
        "four_independent_restarts_per_route": all(len(route_rows[route]) == 4 for route in ROUTES),
        "shared_tensor_sha256_and_count": tensor_manifest["tensor_file"]["sha256"] == "6a8aad49847089cac79ccbe835f459c5971da57adf1e76f3bb2cfe93ba28f737" and tensor_manifest["count"] == 96,
        "main_restart_cv_le_5_percent": all(main_summary[route]["restart_cv_percent"] <= 5.0 for route in ROUTES),
        "pytorch_ort_all96_finite_and_close": aggregate_equivalence["sample_count"] == 96 and aggregate_equivalence["cosine_similarity"] >= 0.999999 and aggregate_equivalence["mean_abs"] <= 1.0e-4 and aggregate_equivalence["max_abs"] <= 0.05,
        "accepted_hc24_to_hc44_outputs_byte_identical": bool(runtime_correctness["accepted_runtime_chain_byte_identical"]),
        "invalid_preliminary_runtime_plus_final_model_excluded": not bool(runtime_correctness["preliminary_probe_compatible_at_final_out0"]),
        "six_pairs_per_isolated_convolution": all(ablations[family]["paired_saving_ms"]["count"] == 6 for family in ablations),
        "thread_scaling_three_restarts_each": all(thread_summary[str(thread)]["timing_ms"]["count"] == 3 for thread in (1, 2, 4, 8)),
        "frozen_final_accuracy_accepted": math.isclose(float(protocol["frozen_accuracy"]["map50_95"]), 0.377211065, rel_tol=0.0, abs_tol=1.0e-12),
    }
    overall_pass = all(gates.values())

    isolated_sum = sum(ablations[family]["paired_saving_ms"]["median"] for family in ("conv1", "conv7", "conv2"))
    attribution = {
        "overall_preliminary_to_final_raw_forward": main_comparisons["preliminary_final_ncnn"],
        "overall_preliminary_to_final_semantic_core": semantic_comparison,
        "isolated_conv1_conv7_conv2_median_saving_sum_ms": isolated_sum,
        "warning": "The isolated medians are measured around different registered parents and must not be added to configuration or framework gains; the sum is descriptive only.",
        "model_only_ablation": "not claimed: preliminary runtime + final model failed final out0 byte-compatibility",
    }

    report = {
        "schema_version": 1,
        "experiment_id": "HC-TENSOR-ABLATION-FOUR-R1",
        "status": "PASS" if overall_pass else "REVIEW_REQUIRED",
        "formal_route_scope": ROUTES,
        "explicit_exclusion": "stock NCNN is not a formal comparison route",
        "input": {
            "sha256": tensor_manifest["tensor_file"]["sha256"],
            "count": tensor_manifest["count"],
            "per_source": tensor_manifest["per_source"],
            "sources": tensor_manifest["sources"],
            "shape_per_tensor": tensor_manifest["shape_per_tensor"],
            "dtype": tensor_manifest["dtype"],
        },
        "raw_forward_boundary": {
            "definition": "one backend forward call on one prebuilt NCHW FP32 tensor; load, decode and preprocessing excluded",
            "contract_warning": "PyTorch/ORT/preliminary NCNN emit decoded 84x8400 predictions; HC-CV44 emits a 1113600-element three-level HALO head and performs D4 decoding outside the graph.",
        },
        "main": main_summary,
        "main_comparisons_vs_final": main_comparisons,
        "semantic_ncnn_pair": semantic_summary,
        "semantic_preliminary_vs_final": semantic_comparison,
        "ablations": ablations,
        "thread_scaling": thread_summary,
        "pytorch_ort_equivalence": equivalence,
        "runtime_output_correctness": runtime_correctness,
        "configuration_compatibility": {
            "packing_0_failed_extract": packing_zero_error,
            "fp16_options_off": smoke_compatibility.get("fp16_options_off"),
            "fp16_options_off_stderr": fp16_off_error,
            "interpretation": "HC-CV44 is mixed INT8/FP16 deployment; disabling all NCNN FP16 options or packing is not a valid strict-FP32 route.",
        },
        "frozen_accuracy": protocol["frozen_accuracy"],
        "attribution": attribution,
        "gates": gates,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    final_main_rows: List[Dict[str, Any]] = []
    for route in ROUTES:
        record = main_summary[route]
        comparison = reduction(record["primary_median_of_restart_means_ms"], final_raw)
        final_main_rows.append(
            {
                "route": LABELS[route],
                "median_restart_mean_ms": record["primary_median_of_restart_means_ms"],
                "mean_restart_mean_ms": record["mean_of_restart_means_ms"],
                "median_p50_ms": record["median_p50_ms"],
                "median_p95_ms": record["median_p95_ms"],
                "restart_cv_percent": record["restart_cv_percent"],
                "speedup_of_final_vs_route": comparison["speedup"],
                "reduction_of_final_vs_route_percent": comparison["reduction_percent"],
            }
        )
    write_csv(
        formal / "main_four_route_summary.csv",
        ["route", "median_restart_mean_ms", "mean_restart_mean_ms", "median_p50_ms", "median_p95_ms", "restart_cv_percent", "speedup_of_final_vs_route", "reduction_of_final_vs_route_percent"],
        final_main_rows,
    )
    write_csv(
        formal / "ablation_contributions.csv",
        ["optimization", "scope", "pairs", "median_control_ms", "median_candidate_ms", "median_saving_ms", "median_saving_percent", "wins", "additive"],
        contribution_rows,
    )
    thread_csv_rows = [
        {
            "threads": thread,
            "median_mean_ms": thread_summary[str(thread)]["timing_ms"]["median"],
            "restart_cv_percent": thread_summary[str(thread)]["timing_ms"]["cv_percent"],
            "median_p95_ms": thread_summary[str(thread)]["median_p95_ms"],
            "speedup_vs_1_thread": thread_summary[str(thread)]["speedup_vs_1_thread"],
            "parallel_efficiency_percent": thread_summary[str(thread)]["parallel_efficiency_percent"],
        }
        for thread in (1, 2, 4, 8)
    ]
    write_csv(
        formal / "thread_scaling_summary.csv",
        ["threads", "median_mean_ms", "restart_cv_percent", "median_p95_ms", "speedup_vs_1_thread", "parallel_efficiency_percent"],
        thread_csv_rows,
    )

    lines = [
        "# HC-TENSOR-ABLATION-FOUR-R1 正式结果",
        "",
        "结论：%s。正式横向比较严格限定为四条路线，未把 stock NCNN 列为第五条路线。" % ("全部预注册门通过" if overall_pass else "存在未通过门，详见下表"),
        "",
        "固定输入为 96 个 `3×640×640` little-endian FP32 张量，三段视频各均匀分层抽取 32 帧；文件 SHA-256 为 `%s`。" % tensor_manifest["tensor_file"]["sha256"],
        "",
        "## 四路线原始前向",
        "",
        "| 路线 | 重启均值中位数 (ms) | p50 (ms) | p95 (ms) | 重启 CV | 最终版相对加速 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for route in ROUTES:
        record = main_summary[route]
        comparison = reduction(record["primary_median_of_restart_means_ms"], final_raw)
        lines.append("| %s | %.3f | %.3f | %.3f | %.2f%% | %.3fx |" % (
            LABELS[route], record["primary_median_of_restart_means_ms"], record["median_p50_ms"],
            record["median_p95_ms"], record["restart_cv_percent"], comparison["speedup"]))
    lines.extend([
        "",
        "边界提醒：前三条路线在图内产生 `84×8400` 解码预测，HC-CV44 输出三尺度 HALO 原始头并在图外做 D4 解码；因此上表是各部署图的原始前向速度，不把跨图差值伪装为纯卷积收益。",
        "",
        "## NCNN 等语义终点（前向 + 解码 + class-aware NMS）",
        "",
        "| 路线 | 前向 (ms) | 解码 (ms) | NMS (ms) | 语义核心 (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
    for route in ("preliminary_final_ncnn", "halo_hc_cv44_final"):
        item = semantic_summary[route]
        lines.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (
            LABELS[route], item["inference_ms"]["median"], item["decode_ms"]["median"],
            item["nms_ms"]["median"], item["semantic_core_ms"]["median"]))
    lines.extend([
        "",
        "等语义口径下，初赛 NCNN → HC-CV44 节省 `%.3f ms`（`%.2f%%`），加速 `%.3fx`。" % (
            semantic_comparison["saving_ms"], semantic_comparison["reduction_percent"], semantic_comparison["speedup"]),
        "",
        "## 单变量卷积消融",
        "",
        "| 优化 | 配对重启 | 中位节省 (ms) | 中位降幅 | 胜场 |",
        "|---|---:|---:|---:|---:|",
    ])
    for family in ("conv1", "conv7", "conv2"):
        item = ablations[family]
        lines.append("| %s | 6 | %.3f | %.2f%% | %d/6 |" % (
            item["label"], item["paired_saving_ms"]["median"], item["paired_saving_percent"]["median"], item["wins"]))
    lines.extend([
        "",
        "三项卷积均固定最终图、权重、96 张量、线程、packing 和注册输出；HC24→HC44 的 `20/21/out0` 在全部张量上逐字节一致。各项存在父版本交互，不能与框架迁移或线程收益机械相加。",
        "",
        "## 线程扩展性（诊断，非可加贡献）",
        "",
        "| 线程 | 中位均值 (ms) | 相对 1 线程加速 | 并行效率 |",
        "|---:|---:|---:|---:|",
    ])
    for thread in (1, 2, 4, 8):
        item = thread_summary[str(thread)]
        lines.append("| %d | %.3f | %.3fx | %.1f%% |" % (
            thread, item["timing_ms"]["median"], item["speedup_vs_1_thread"], item["parallel_efficiency_percent"]))
    lines.extend([
        "",
        "## 一致性与兼容性",
        "",
        "- PyTorch 与 ORT 对全部 96 张量的整体余弦相似度为 `%.12f`，mean-abs=`%.8g`，max-abs=`%.8g`。" % (
            aggregate_equivalence["cosine_similarity"], aggregate_equivalence["mean_abs"], aggregate_equivalence["max_abs"]),
        "- 当前最终准确率继续冻结为 COCO mAP50-95=`%.9f`；该实验只改变测速输入，不重新选择模型。" % float(protocol["frozen_accuracy"]["map50_95"]),
        "- `preliminary runtime + final model` 的最终 `out0` 与 HC24 不一致，因此没有虚构“纯模型收益”；该组合只保留为失败兼容性探针。",
        "- packing=0 与关闭全部 NCNN FP16 选项均无法完成 extract；HC-CV44 是 mixed INT8/FP16 部署，二者不能命名为可比的“严格 FP32 版本”。",
        "",
        "## 预注册门",
        "",
    ])
    for name, passed in gates.items():
        lines.append("- `%s`: %s" % (name, "PASS" if passed else "FAIL"))
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(report_path), "markdown": str(markdown_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
