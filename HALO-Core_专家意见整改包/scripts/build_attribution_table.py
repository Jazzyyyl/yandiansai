#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FIELDS = [
    "scope", "category", "experiment_id", "optimization", "control", "candidate", "metric",
    "before_ms", "after_ms", "observed_saving_ms", "observed_speedup",
    "credited_final_self_ms", "decision", "self_developed", "aggregate",
    "final_claim_role", "model_identity", "evidence", "notes",
]


def numeric_row(*, before: float | None = None, after: float | None = None, **values: Any) -> dict[str, Any]:
    row = {field: "" for field in FIELDS}
    row.update(values)
    if before is not None:
        row["before_ms"] = f"{before:.9f}"
    if after is not None:
        row["after_ms"] = f"{after:.9f}"
    if before is not None and after is not None:
        row["observed_saving_ms"] = f"{before - after:.9f}"
        row["observed_speedup"] = f"{before / after:.9f}"
    return row


def comparison_row(node: dict[str, float], **values: Any) -> dict[str, Any]:
    return numeric_row(before=float(node["control_ms"]), after=float(node["candidate_ms"]), **values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-report", type=Path, required=True)
    parser.add_argument("--final-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    strict = json.loads(args.strict_report.read_text(encoding="utf-8"))
    final = json.loads(args.final_report.read_text(encoding="utf-8"))
    if strict.get("decision") != "PASS_TIMING_MATRIX":
        raise ValueError("strict framework matrix is not PASS_TIMING_MATRIX")
    if final.get("decision") != "PASS_FINAL_MODEL_MATRIX":
        raise ValueError("final confirmation matrix is not PASS_FINAL_MODEL_MATRIX")

    rows: list[dict[str, Any]] = []
    sc = strict["phases"]["strict"]["comparisons"]
    for key, experiment_id, optimization, control, candidate, decision, note in (
        ("pytorch_to_ort", "HC-F-PT-ORT", "框架/后端迁移：PyTorch JIT→ONNX Runtime", "PyTorch JIT", "ONNX Runtime", "CONTEXT_ONLY", "同一原始图 strict FP32；不计 HALO 自研。"),
        ("pytorch_to_ncnn_stock", "HC-F-PT-NCNN", "框架/后端迁移：PyTorch JIT→stock NCNN", "PyTorch JIT", "stock NCNN", "CONTEXT_ONLY", "同一原始图 strict FP32；不计 HALO 自研。"),
        ("ort_to_ncnn_stock", "HC-F-ORT-NCNN", "强基线校验：ONNX Runtime→stock NCNN", "ONNX Runtime", "stock NCNN", "NEGATIVE_CONTEXT", "NCNN 在该 strict FP32 原始图上慢于 ORT，证明没有选择弱基线。"),
        ("ncnn_stock_to_halo_runtime_on_original_graph", "HC-K-ORIGINAL-NOHIT", "累计 HALO 运行时用于原始图", "stock NCNN", "HALO runtime", "NO_MATERIAL_GAIN", "同一原始图几乎无收益，支持 shape-specific 而非泛化框架加速的边界。"),
    ):
        rows.append(comparison_row(
            sc[key], scope="STRICT_ORIGINAL_GRAPH", category="F" if experiment_id.startswith("HC-F") else "K",
            experiment_id=experiment_id, optimization=optimization, control=control, candidate=candidate,
            metric="model_forward_restart_mean_ms", credited_final_self_ms="0", decision=decision,
            self_developed="false" if experiment_id.startswith("HC-F") else "true", aggregate="false",
            final_claim_role="FRAMEWORK_CONTEXT" if experiment_id.startswith("HC-F") else "NEGATIVE_CONTROL",
            model_identity="original YOLO11n strict FP32", evidence="results/formal_strict/report.json", notes=note,
        ))

    fc = final["comparisons"]
    final_specs = (
        ("model_architecture_and_tail_composite", "HC-G-FINAL-COMPOSITE", "最终模型结构/训练/精确尾部复合收益", "original stock NCNN detection", "final HALO model on stock NCNN", "G", "MODEL_COMPOSITE", "false", "false"),
        ("cumulative_runtime_same_final_model", "HC-K-CUMULATIVE", "累计运行时（不含 HC39/HC44 开关）", "final stock runtime", "final patched runtime flags00", "K", "SELF_RUNTIME", "true", "false"),
        ("hc39_isolated_same_final_model", "HC-K-HC39", "HC39/HC40 conv7 稀疏 padding + outlined 热路径", "flags00", "flags10", "K", "SELF_RUNTIME", "true", "false"),
        ("hc44_isolated_on_hc39_parent", "HC-K-HC44", "HC44 conv2 shape-first + outlined H10 热路径", "flags10", "flags11", "K", "SELF_RUNTIME", "true", "false"),
        ("total_self_runtime_same_final_model", "HC-K-FINAL-TOTAL", "同最终模型自研运行时累计净收益", "final stock runtime", "final flags11 runtime", "K", "SELF_RUNTIME_AGGREGATE", "true", "true"),
        ("original_to_final_composite_endpoint", "HC-ENDPOINT", "原始 NCNN→最终 HALO 部署端点", "original stock NCNN detection", "final HALO flags11 detection", "G+K", "ENDPOINT_COMPOSITE", "false", "true"),
    )
    for key, experiment_id, optimization, control, candidate, category, role, self_dev, aggregate in final_specs:
        node = fc[key]
        credited = float(node["saving_ms"]) if role in {"SELF_RUNTIME", "SELF_RUNTIME_AGGREGATE"} else 0.0
        rows.append(comparison_row(
            node, scope="PRIMARY_FINAL_MODEL", category=category, experiment_id=experiment_id,
            optimization=optimization, control=control, candidate=candidate,
            metric="detection_level_restart_mean_ms", credited_final_self_ms=f"{credited:.9f}",
            decision="KEEP", self_developed=self_dev, aggregate=aggregate, final_claim_role=role,
            model_identity="final param 790333… / bin e8357b…; default precision",
            evidence="results/formal_final_model_confirm/report.json",
            notes="相邻同模型 A/B；aggregate 行不可与其子项再次相加。" if role.startswith("SELF_RUNTIME") else "不同模型/尾部时仅作具名复合收益。",
        ))

    rows.append(numeric_row(
        before=45.03308, after=33.90798, scope="EXCLUDED_NEGATIVE", category="P",
        experiment_id="HC-P-PACKING-A4", optimization="NCNN packing=0→1 参数敏感性",
        control="portable HC-CV12 packing0", candidate="portable HC-CV12 packing1",
        metric="model_forward_restart_mean_ms", credited_final_self_ms="0", decision="INVALID_NUMERIC_GATE",
        self_developed="false", aggregate="false", final_claim_role="EXCLUDED",
        model_identity="secondary HC-CV12 branch bin 256b1502…",
        evidence="results/consistency_failures/portable_packing/report.json",
        notes="虽观察到 24.7% 速度差，但 max abs=7.125、mean abs=0.160729314、cosine=0.999899823，贡献计 0。",
    ))

    historical = [
        ("G", "HC-D1-R1", "紧凑异构 RegMax 检测头 + 有界残差", "D0", "D1", 94.053666667, 87.622865333, "KEEP", "true", "结构/尾部复合；初始 checkpoint。"),
        ("K", "HC-D2-R1", "分类优先筛选 + streaming top-k", "D1 tail", "D2 tail", 6.620862, 1.654804, "KEEP", "true", "严格 FP32；357/357 检测完全匹配。"),
        ("K", "HC-D3-R1", "精确 softmax/期望/残差融合", "D2 tail", "D3 tail", 1.654804, 1.655784, "HOLD_NO_STANDALONE_GAIN", "true", "为 D4 提供结构基础；单项不计速度贡献。"),
        ("K", "HC-D4-R1", "AArch64 NEON 四 anchor 精确 DFL", "D3 tail", "D4 tail", 1.655784, 0.859087, "KEEP", "true", "严格 FP32；零缺失/新增/类别不符。"),
        ("K", "HC-D5-R1", "位级 exp 近似", "D4 tail", "D5 tail", 0.859087, 0.856391667, "DROP_CORRECTNESS", "true", "9 缺失/6 新增，速度贡献计 0。"),
        ("K", "HC-RT7-1X1-R1", "FP16 pack8 1×1 精确微核", "base runtime", "RT7 runtime", 32.475824333, 32.027421333, "KEEP", "true", "默认精度 1.014001×；raw max abs=0。"),
        ("U", "HC-CV17-R2", "NCNN ARM 上游补丁回移", "base NCNN", "upstream patch", 28.967514286, 28.721300000, "KEEP_UPSTREAM", "false", "上游基础，永不计 HALO 自研。"),
        ("K", "HC-CV19-R3", "选定 1×1 卷积精确 SiLU epilogue", "parent", "fused", 28.948511111, 28.581900000, "KEEP", "true", "8/9 胜，输出逐字节一致。"),
        ("K", "HC-CV18-A-R1", "Concat→INT8 分段量化（cat10）", "parent", "segmented", 28.360942857, 27.642400000, "KEEP", "true", "7/7 胜，输出逐字节一致。"),
        ("K", "HC-CV24-R1", "B+C 全因子最终组合", "parent", "a0_b1_c1", 28.718060000, 27.396520000, "KEEP", "true", "存在交互；不得把 B、C 与组合重复相加。"),
        ("K", "HC-CV32-CONV1-FINAL-R1", "conv1 no-pad + Ho16 直接 FP16 kernel", "HC-CV24", "HC-CV32", 0.0, 0.0, "KEEP", "true", "fixed100 中位节省 1.142700 ms；完整视频节省 1.089947 ms。"),
        ("K", "HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-FORMAL-VIDEO-R1", "conv7 稀疏 padding + outlined thunk", "HC-CV32", "HC-CV40", 27.817597061, 27.350347779, "KEEP", "true", "25,794 帧，三场 3/3；输出一致。"),
        ("K", "HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3", "conv2 shape-first + outlined H10", "HC-CV40", "HC-CV44", 27.378967558, 26.673230643, "KEEP", "true", "25,794 帧，三场 3/3；输出一致。"),
        ("K", "HC-CV52-FORMAL-VIDEO-R1", "conv4 Winograd micro-pack12", "HC-CV44", "HC-CV52", 26.284196115, 26.016452997, "DROP_VIDEO_GATE", "true", "fixed100 KEEP，但视频 P95/完整均值门禁失败，部署贡献计 0。"),
        ("K", "HC-CV54-DEV-R1", "conv4 单 OpenMP team/barrier", "parent", "candidate", 0.0, 0.0, "DROP_REGRESSION", "true", "均值中位回退 0.1027 ms；贡献计 0。"),
        ("K", "HC-CV55A-DEV-R1", "conv4 专用线程数 6/4", "t8", "t6/t4", 0.0, 0.0, "DROP_REGRESSION", "true", "分别回退 1.9228/1.5167 ms；贡献计 0。"),
        ("K", "HC-CV56-R2", "conv4 direct packed-B phase", "parent phase", "direct phase", 0.0, 0.0, "DROP_BELOW_GATE", "true", "中位仅节省 0.01491 ms，低于 0.08 ms 门槛。"),
    ]
    for category, experiment_id, optimization, control, candidate, before, after, decision, self_dev, note in historical:
        real_times = before > 0 and after > 0
        row = numeric_row(
            before=before if real_times else None, after=after if real_times else None,
            scope="SECONDARY_BRANCH", category=category, experiment_id=experiment_id,
            optimization=optimization, control=control, candidate=candidate,
            metric="historical paired fixed100/video metric", credited_final_self_ms="0",
            decision=decision, self_developed=self_dev, aggregate="false",
            final_claim_role="SECONDARY_MECHANISM_ONLY",
            model_identity="historical/secondary checkpoint; not final bin e8357b…",
            evidence="submission/optimization_ledger_R3.csv or HALO-Core_卷积优化证据/registry.csv",
            notes=note,
        )
        if not real_times:
            if experiment_id == "HC-CV32-CONV1-FINAL-R1":
                row["observed_saving_ms"] = "1.142700000"
            elif experiment_id == "HC-CV54-DEV-R1":
                row["observed_saving_ms"] = "-0.102700000"
            elif experiment_id == "HC-CV55A-DEV-R1":
                row["observed_saving_ms"] = "-1.922800000/-1.516700000"
            elif experiment_id == "HC-CV56-R2":
                row["observed_saving_ms"] = "0.014910000"
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
