from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a comprehensive optimization experiment compendium")
    parser.add_argument("--final-evidence-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--core-json", default="results/json/core_innovation_comparison.json")
    parser.add_argument("--route-json", default="results/json/final_route_profiles.json")
    parser.add_argument("--audit-json", default="results/json/final_delivery_audit.json")
    parser.add_argument("--val-csv", default="results/raw_csv/val_coco2017_matrix.csv")
    parser.add_argument("--pytorch-baseline-json", default="results/json/model_select_yolo11n_pytorch.json")
    parser.add_argument("--out-md", default="docs/report/optimization_experiment_compendium.md")
    parser.add_argument("--out-json", default="results/json/optimization_experiment_compendium.json")
    parser.add_argument("--evidence-csv", default="results/raw_csv/optimization_experiment_evidence_index.csv")
    parser.add_argument("--archive-json", default="results/json/experiment_archive_index.json")
    parser.add_argument("--archive-md", default="docs/report/experiment_archive_index.md")
    parser.add_argument("--archive-csv", default="results/raw_csv/experiment_archive_index.csv")
    parser.add_argument("--timeline-csv", default="results/raw_csv/experiment_timeline_index.csv")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_text(path: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    fields = ["section", "artifact", "role", "status", "how_to_use"]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def exists(path: str) -> str:
    return "present" if Path(path).exists() else "missing"


def val_rows_for_full(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out = []
    for row in rows:
        serialized = json.dumps(row, ensure_ascii=False).lower()
        if "legacy_model" in serialized:
            continue
        if "yolo11" not in serialized:
            continue
        source = row.get("source", "")
        tag = row.get("tag", "")
        if "val2017.yaml" in source or "full" in tag or "coco_val2017_full" in tag:
            out.append(row)
    return out


def table_line(values: List[Any]) -> str:
    return "| " + " | ".join(str(v) for v in values) + " |"


def artifact(section: str, artifact_path: str, role: str, how_to_use: str) -> Dict[str, str]:
    return {
        "section": section,
        "artifact": artifact_path,
        "role": role,
        "status": exists(artifact_path),
        "how_to_use": how_to_use,
    }


def baseline_metric_line(pytorch_baseline: Dict[str, Any]) -> str:
    total = pytorch_baseline.get("total_ms", {})
    inference = pytorch_baseline.get("inference_ms", {})
    fps = pytorch_baseline.get("fps_mean", 0.0)
    if not isinstance(total, dict):
        total = {}
    if not isinstance(inference, dict):
        inference = {}
    return (
        f"总耗时 `{float(total.get('mean', 0.0) or 0.0):.2f}` ms/image，"
        f"模型推理 `{float(inference.get('mean', 0.0) or 0.0):.2f}` ms/image，"
        f"约 `{float(fps or 0.0):.2f}` FPS"
    )


def build_evidence_index() -> List[Dict[str, str]]:
    rows = [
        artifact("final", "docs/report/final_evidence_package.md", "最终证据包正文", "报告正文中的最终路线、创新点、负结果可直接引用"),
        artifact("final", "results/json/final_evidence_package.json", "最终证据包结构化数据", "作为所有最终数字的机器可追溯来源"),
        artifact("final", "docs/report/final_route_profiles.md", "最终路线画像", "用于解释 640 高精度路线、576 速度路线和视频链路候选"),
        artifact("final", "docs/report/core_innovation_comparison.md", "核心创新对比矩阵", "用于写创新点对比表和取舍逻辑"),
        artifact("final", "docs/report/delivery_writing_blueprint.md", "交付写作蓝图", "用于把证据转换为报告、PPT 和答辩 claim register"),
        artifact("final", "results/raw_csv/delivery_claim_register.csv", "交付 claim register", "用于检查每条可写结论的证据和限定语"),
        artifact("final", "docs/report/final_delivery_audit.md", "最终交付审计", "用于证明关键材料、视频、图表和证据包齐全"),
        artifact("accuracy", "docs/report/public_dataset_accuracy.md", "公开数据集精度报告", "用于写 COCO val2017 数据集口径和精度门禁"),
        artifact("accuracy", "results/raw_csv/val_coco2017_matrix.csv", "COCO 精度矩阵 CSV", "用于生成主精度表"),
        artifact("baseline", "docs/report/model_selection.md", "模型选择报告", "用于解释 YOLO11n PyTorch baseline、ORT、NCNN、INT8 的选择"),
        artifact("video", "docs/report/video_benchmark_real.md", "早期视频 E2E benchmark", "用于写 ORT/INT8/NCNN 初始视频对比"),
        artifact("video", "docs/report/perlevel_yuv_direct_video_gate_100f.md", "YUV direct no-output gate", "用于写最高视频链路收益"),
        artifact("video", "docs/report/perlevel_yuv_direct_video_output_100f.md", "YUV direct output-video gate", "用于写可演示正式输出路径"),
        artifact("video", "videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4", "candidate 输出视频", "用于答辩演示"),
        artifact("direction1", "docs/report/winograd_n88_delivery_candidate.md", "Winograd-N88 交付候选", "用于写源码级 NCNN 热分支创新"),
        artifact("direction1", "docs/report/winograd_img576_tile_sweep_summary.md", "576 tile-only sweep", "用于写为什么停止 tile-only 迁移"),
        artifact("direction1", "docs/report/winograd_e2e_gap_analysis.md", "Winograd E2E gap 分析", "用于解释 microbench 与真实 E2E 差异"),
        artifact("direction1", "docs/report/convolution_kernel_optimization_audit.md", "卷积核优化审计", "用于写卷积方向探索边界"),
        artifact("direction1", "docs/report/convolution_kernel_route_map.md", "卷积核路线图", "用于写方向一后续可能性"),
        artifact("direction2", "docs/report/first_layer_fusion_feasibility.md", "首层/YUV/预处理融合可行性", "用于写视频链路优化推理"),
        artifact("direction2", "docs/report/operator_time_priority.md", "耗时优先级图", "用于说明为什么先优化高占比链路"),
        artifact("direction3", "docs/report/d3_direction3_structure_innovation.md", "方向三结构创新总述", "用于写 RegMax/RP-DFL/DRP/DecodeAware 的研究脉络"),
        artifact("direction3", "docs/report/d3_perlevel_precision_recovery_final.md", "per-level 精度恢复", "用于写方向三最终结构候选"),
        artifact("direction3", "docs/report/d3_perlevel_r6_centeraware_recovery.md", "R6 center-aware recovery", "用于写训练-导出-底层解码一致性"),
        artifact("quant", "results/json/ncnn_int8_calib500_native_e2e_100f.json", "NCNN INT8 E2E", "用于写 INT8 负结果"),
        artifact("quant", "results/json/ncnn_mixed_int8_summary.json", "mixed INT8 汇总", "用于写 protected mixed-INT8 负结果"),
        artifact("activation", "docs/report/hardswish_approx_operator.md", "HardSwish 近似", "用于写速度有收益但精度失败"),
        artifact("activation", "docs/report/fastsilu_lut_operator.md", "FastSiLU LUT", "用于写误差低但无 E2E 收益"),
        artifact("aor", "docs/report/aor_fast_math_stage3_summary.md", "AOR fast-math 阶段总结", "用于写 AOR 只适合 DFL 热区的结论"),
        artifact("aor", "docs/report/aorlib_tail_conf0p001_fullgate_gate.md", "AOR libmath tail gate", "用于写官方 AOR 接入门禁"),
        artifact("attention", "results/json/attention_ablation_summary.json", "Attention/C2PSA 消融", "用于写结构消融负结果"),
        artifact("figures", "results/figures/final_evidence/final_route_latency.png", "最终路线延迟图", "用于报告/PPT 图表"),
        artifact("figures", "results/figures/final_evidence/innovation_speedup.png", "创新点加速图", "用于报告/PPT 图表"),
        artifact("figures", "results/figures/final_evidence/rejected_candidate_speedup.png", "负结果速度图", "用于说明取舍"),
        artifact("archive", "docs/report/experiment_archive_index.md", "交付实验档案索引", "用于追溯正式交付叙事相关报告、JSON、CSV"),
        artifact("archive", "results/json/experiment_archive_index.json", "交付实验档案摘要", "用于检查档案数量和分类覆盖"),
        artifact("archive", "results/raw_csv/experiment_archive_index.csv", "交付实验档案 CSV", "用于按分类筛选正式实验文件"),
        artifact("archive", "results/raw_csv/experiment_timeline_index.csv", "阶段实验日志 CSV", "用于按时间线写实验过程"),
    ]
    return rows


def build_markdown(
    package: Dict[str, Any],
    core: Dict[str, Any],
    routes: Dict[str, Any],
    audit: Dict[str, Any],
    val_rows: List[Dict[str, str]],
    evidence_rows: List[Dict[str, str]],
    archive: Dict[str, Any],
    pytorch_baseline: Dict[str, Any],
) -> List[str]:
    timestamp = time.strftime("%F %T")
    final_routes = package.get("routes", [])
    innovations = package.get("innovations", [])
    rejected = package.get("rejected", [])
    core_rows = core.get("rows", [])

    lines: List[str] = [
        "# 优化实验总梳理材料",
        "",
        f"生成时间：{timestamp}",
        "",
        "## 0. 使用说明",
        "",
        "这份材料用于把近期所有优化探索收束成后续交付报告、PPT、答辩问答的写作底稿。它不替代最终报告，而是回答四个问题：做过什么、为什么这么做、哪些有效、哪些不能宣称为主路线。",
        "",
        "使用建议：",
        "",
        "- 正文主线优先引用“最终路线”“核心创新点”“关键负结果”。",
        "- 附录放完整实验矩阵、失败路线和证据索引。",
        "- 答辩时强调数据闭环：公开 COCO 精度、飞腾端 E2E 性能、脚本可复现、负结果不隐瞒。",
        "",
        "## 1. 当前总结论",
        "",
        f"- 最终交付审计状态：`{audit.get('status', 'unknown')}`，通过 `{audit.get('passed_checks', '?')}/{audit.get('total_checks', '?')}` 项检查。",
        f"- 初始基线：`YOLO11n PyTorch FP32`，{baseline_metric_line(pytorch_baseline)}；证据 `results/json/model_select_yolo11n_pytorch.json`。",
        "- 高精度默认路线：`YOLO11n + NCNN FP32 + 640`。",
        "- 速度优先路线：`YOLO11n + NCNN FP32 + 576 size-specific export`。",
        "- 当前最强视频链路优化：`per-level RegMax tail + FFmpeg linked YUV420p direct NEON/OMP`。",
        "- 源码级候选创新：`NCNN Winograd-N88 hot branch`，已通过 relaxed industrial gate。",
        "- INT8、HardSwish、FastSiLU-LUT、attention 无训练消融等保留为负结果或消融证据，不进入最终主路线。",
        "",
        "## 2. 最终路线矩阵",
        "",
        table_line(["Profile", "Route", "Role", "mAP50", "mAP50-95", "Native ms/frame", "Native FPS", "Evidence"]),
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in final_routes:
        lines.append(
            table_line(
                [
                    row.get("profile", ""),
                    row.get("route", ""),
                    row.get("role", ""),
                    row.get("map50", ""),
                    row.get("map5095", ""),
                    row.get("native_ms_frame", ""),
                    row.get("native_fps", ""),
                    f"`{row.get('evidence_json', '')}`",
                ]
            )
        )

    lines.extend(
        [
            "",
            "写作口径：640 路线承担最终精度稳定性，576 路线承担速度优先交付；二者都必须和 COCO full 结果绑定，避免只用 demo 视频证明精度。",
            "",
            "## 2.1 Baseline 定义",
            "",
            "正式交付材料中只采用 YOLO11n 作为模型主线。baseline 分成三类口径，避免把单图 smoke、COCO full 和视频 E2E 混成一个数字：",
            "",
            table_line(["Baseline", "用途", "关键数字", "证据"]),
            "|---|---|---|---|",
            table_line(["YOLO11n PyTorch FP32", "初始工程基线", baseline_metric_line(pytorch_baseline), "`results/json/model_select_yolo11n_pytorch.json`"]),
            table_line(["YOLO11n PyTorch FP32 / COCO full", "公开精度参考基线", "mAP50 `0.5481`，mAP50-95 `0.3917`，COCO full validation total `296.21` ms/img", "`results/raw_csv/val_coco2017_matrix.csv`"]),
            table_line(["YOLO11n ORT FP32", "通用 CPU 部署基线", "mAP50 `0.5471`，mAP50-95 `0.3906`，COCO full inference `61.97` ms/img", "`results/json/val_coco_val2017_full_yolo11n_ort_fp32.json`"]),
            "",
            "## 3. 公开标准数据集精度闭环",
            "",
            "赛题未限定私有业务场景，因此最终精度依据采用 COCO val2017 full。subset-500/subset-1000 用于迭代筛选，COCO8 和 demo 视频只做 smoke test。",
            "",
            table_line(["Model/Route", "Engine", "mAP50", "mAP50-95", "Precision", "Recall", "Inf ms/img", "Decision"]),
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in val_rows_for_full(val_rows):
        lines.append(
            table_line(
                [
                    row.get("model", row.get("candidate", "")),
                    row.get("engine", ""),
                    row.get("map50", ""),
                    row.get("map5095", ""),
                    row.get("mp", row.get("precision", "")),
                    row.get("mr", row.get("recall", "")),
                    row.get("speed_ms", row.get("mean_ms", row.get("inf_ms", ""))),
                    row.get("decision", ""),
                ]
            )
        )
    lines.extend(
        [
            "",
            "核心结论：YOLO11n NCNN FP32 相比 YOLO11n PyTorch/ORT FP32 的 full COCO 精度基本保持，同时将部署侧推理时间从 PyTorch/ORT 的高耗时基线推进到可交付的 NCNN FP32 路线。",
            "",
            "## 4. 核心创新点与可写入正文的成果",
            "",
            table_line(["ID", "Name", "Mechanism", "Metric", "Baseline", "Optimized", "Speedup", "Decision", "Evidence"]),
            "|---|---|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in innovations:
        lines.append(
            table_line(
                [
                    row.get("id", ""),
                    row.get("name", ""),
                    row.get("mechanism", ""),
                    row.get("metric", ""),
                    row.get("baseline_ms", ""),
                    row.get("optimized_ms", ""),
                    row.get("speedup", ""),
                    row.get("decision", ""),
                    f"`{row.get('evidence', '')}`",
                ]
            )
        )

    lines.extend(
        [
            "",
            "建议正文写法：",
            "",
            "- `A/A-real` 写成飞腾 CPU 上 NCNN packing/layout 的体系化选择，而不是简单打开开关。",
            "- `A2` 写成度量闭环创新：没有这个 native tensor E2E，后续底层优化很容易被 Python wrapper 噪声误导。",
            "- `G` 写成 size-specific export 策略：重新导出模型，而不是把固定 640 模型直接 resize。",
            "- `H` 写成源码级热分支候选：收益不大但技术深，且输出完全一致，适合答辩展示深度探索。",
            "- `I/I-output` 写成视频链路组合优化：从 benchmark-only 推进到可画框、可编码的正式演示路径。",
            "",
            "## 4.1 需要突出的主创新与潜力方向",
            "",
            table_line(["层级", "创新方向", "当前证据", "为什么有潜力", "交付写法"]),
            "|---|---|---|---|---|",
            table_line(["主创新 1", "飞腾感知的 NCNN packing/layout + native E2E 测量闭环", "`A/A-real/A2`，最高 `1.3598x`，native E2E `1.1621x`", "直接作用在模型主耗时段，且有真实 COCO tensor 与视频 tensor 双证据", "硬件适配和测量体系创新"]),
            table_line(["主创新 2", "YUV420p direct 视频链路 + per-level tail 组合", "`I` no-output `1.1906x`，`I-output` 正式输出 `1.0594x`", "不是单算子 microbench，而是读帧、预处理、解码尾部、输出视频的组合优化", "端到端流水线创新"]),
            table_line(["深度候选 1", "NCNN Winograd-N88 源码级热分支", "`H` tensor `1.0163x`，输出 exact", "收益小但技术深，说明我们进入 NCNN kernel、tile、pack8 和缓存路径", "源码级算子创新候选"]),
            table_line(["深度候选 2", "RegMax/DecodeAware/per-level DFL 训练-导出-解码协同", "per-level tail 已能接入视频链路", "如果后续精度恢复成功，可形成我们自己的模型结构-底层解码联合方案", "高创新潜力分支"]),
            table_line(["保留方向", "AOR/fast-math 与 DFL/top-k 融合", "microbench 有局部价值，默认 E2E 占比不足", "未来若把 class gate、DFL decode、TopK 下沉为 fused tail kernel，有机会放大收益", "潜力方向，不写成当前主成果"]),
            "",
            "## 5. 负结果与取舍边界",
            "",
            table_line(["ID", "Candidate", "Best variant", "Speedup", "Accuracy/smoke signal", "Failure reason", "Decision", "Evidence"]),
            "|---|---|---|---:|---|---|---|---|",
        ]
    )
    for row in rejected:
        lines.append(
            table_line(
                [
                    row.get("id", ""),
                    row.get("name", ""),
                    row.get("best_variant", ""),
                    row.get("speedup", ""),
                    row.get("accuracy_signal", ""),
                    row.get("failure_reason", ""),
                    row.get("decision", ""),
                    f"`{row.get('evidence', '')}`",
                ]
            )
        )

    lines.extend(
        [
            "",
            "这些负结果很重要：它们证明我们不是只挑好看的数字，而是按统一 gate 进行取舍。交付报告中建议用一张“失败路线表”说明 INT8、activation approximation、attention ablation 为什么没有进入最终路线。",
            "",
            "## 6. 按阶段梳理我们的实验路线",
            "",
            "### 6.1 阶段 P0-P2：环境、模型与公开数据集",
            "",
            "- 在飞腾 Kylin/aarch64 环境搭建 Python、Ultralytics、ONNX Runtime、NCNN、FFmpeg dev 等运行环境。",
            "- 以 YOLO11n PyTorch FP32 作为初始 baseline，记录 200ms 级单图推理基线，再建立 ORT、NCNN 的统一对比。",
            "- 确认赛题可使用公开标准数据集后，固定 COCO val2017 full 作为最终精度主证据。",
            "- 产物：`scripts/23_prepare_coco.sh`、`scripts/24_validate_public_matrix.sh`、`scripts/25_accuracy_gate.sh`、`docs/report/public_dataset_accuracy.md`。",
            "",
            "### 6.2 阶段 P3-P5：后端迁移与主路线选择",
            "",
            "- PyTorch 作为训练/参考基线，ORT FP32 作为通用 CPU baseline，NCNN FP32 作为飞腾 ARM 部署后端。",
            "- COCO full 证明 YOLO11n NCNN FP32 精度损失极小，速度显著优于 ORT。",
            "- ORT INT8 QDQ 和 NCNN INT8/mixed INT8 均未通过速度+精度双门禁，因此不进入主线。",
            "",
            "### 6.3 阶段 P6-P8：视频流水线与 native 测量闭环",
            "",
            "- 建立 100 帧视频 E2E benchmark，记录 read/preprocess/inference/decode/NMS/draw/encode。",
            "- 建立 native tensor E2E，剥离 Python wrapper，作为底层算子优化的统一门禁。",
            "- 通过 operator time priority 明确高耗时区域：conv、layout、video read/preprocess、swish，而不是盲目优化小占比 NMS。",
            "",
            "### 6.4 方向一：NCNN 源码级算子优化",
            "",
            "- 深入分析 convolution kernels、Winograd63、1x1、3x3s2、packing、tile schedule。",
            "- 尝试 exact-shape kernel、Winograd input/output path、N88 tile、576 tile-only transfer。",
            "- 正结果：N88 在 640 热分支上通过 relaxed gate，tensor speedup `1.0163x`，video total `1.0155x`，输出完全一致。",
            "- 负结论：576 tile-only sweep 最好正式结果约 `1.0055x`，不足以进入主线；单独优化 Winograd transform/pack 容易被调度、cache、allocator 和分支成本抵消。",
            "",
            "### 6.5 方向二：端到端预处理与视频链路优化",
            "",
            "- 配置 FFmpeg dev、Ne10、AOR 等库，分析哪些库适合视频 decode/scale/color/resize。",
            "- 重点推进 FFmpeg linked + YUV420p direct NEON/OMP，避免 pipe/BGR/CHW 物化。",
            "- 正结果：per-level tail + YUV direct no-output gate 从 `32.4651` 到 `27.2687` ms/frame，`1.1906x`。",
            "- 进一步主干化：output-video gate 支持画框和编码，从 `36.6881` 到 `34.6322` ms/frame，`1.0594x`，可用于答辩演示。",
            "",
            "### 6.6 方向三：模型结构与训练参与优化",
            "",
            "- 从 naive RegMax4/8 到 RP-DFL、DRP-DFL、DecodeAware9、RegMax10 KD、per-level RegMax12、center-aware recovery，逐步探索训练-导出-底层解码一致性。",
            "- 关键经验：只压缩 DFL bins 会严重损伤定位；必须保持距离范围、中心定义和导出/解码一致。",
            "- DecodeAware9/RegMax12 证明结构改造可部署，但严格 COCO 精度仍低于 YOLO11n FP32 主线。",
            "- per-level RegMax12 + perlevel_tail_fast 成为最强结构创新证据，并已和 YUV direct 视频链路组合。",
            "",
            "### 6.7 方向四：量化、激活近似与 fast-math",
            "",
            "- ORT INT8 QDQ、NCNN full INT8、protected mixed INT8 均未通过速度+精度双门禁。",
            "- HardSwish 有速度收益但 COCO 损失过大；FastSiLU-LUT 误差低但 E2E 无收益。",
            "- AOR fast-math 在 DFL microbench 上有效，但 DFL decode 总占比太小，默认场景 E2E 收益不足；适合保留为 DFL+TopK 融合方向。",
            "",
            "## 7. 核心创新对比矩阵",
            "",
            table_line(["Route", "Status", "Mechanism", "mAP50", "mAP50-95", "Video FPS", "Decision"]),
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in core_rows:
        lines.append(
            table_line(
                [
                    row.get("route", ""),
                    row.get("status", ""),
                    row.get("mechanism", ""),
                    f"{float(row.get('map50', 0) or 0):.4f}",
                    f"{float(row.get('map5095', 0) or 0):.4f}",
                    f"{float(row.get('video_fps', 0) or 0):.2f}",
                    row.get("decision", ""),
                ]
            )
        )

    lines.extend(
        [
            "",
            "## 8. 交付报告写作建议",
            "",
            "建议最终交付材料按以下结构组织：",
            "",
            "1. 赛题理解与硬件环境：强调飞腾 CPU、aarch64、Linux 用户态 AI 推理吞吐优化。",
            "2. 数据集与评价口径：COCO val2017 full 是精度主证据，视频只做 E2E 性能和演示。",
            "3. Baseline：YOLO11n PyTorch FP32、YOLO11n ORT FP32、YOLO11n NCNN FP32、INT8 初筛。",
            "4. 优化总路线：从后端迁移、布局选择、native 测量，到模型结构和源码级 kernel。",
            "5. 核心创新点：A/A2/G/H/I/I-output，每个创新点给机制、数字、证据路径。",
            "6. 负结果：INT8、HardSwish、FastSiLU、attention、native full-video 初版、576 tile-only。",
            "7. 最终路线与可复现：脚本、JSON、CSV、报告、视频、审计结果。",
            "",
            "建议图表：",
            "",
            "- 最终路线延迟柱状图：`results/figures/final_evidence/final_route_latency.png`。",
            "- 创新点加速图：`results/figures/final_evidence/innovation_speedup.png`。",
            "- 负结果速度图：`results/figures/final_evidence/rejected_candidate_speedup.png`。",
            "- 视频链路阶段耗时表：来自 `perlevel_yuv_direct_video_output_100f.md`。",
            "- COCO full 精度表：来自 `public_dataset_accuracy.md` 和 `val_coco2017_matrix.csv`。",
            "",
            "## 9. 不应过度宣称的内容",
            "",
            "- 不宣称 INT8 是最终加速路线；当前 INT8 在飞腾端没有赢过 packed FP32。",
            "- 不把 demo 视频当作 mAP 精度证据；mAP 只引用 COCO val2017。",
            "- 不宣称 Winograd-N88 已带来大幅加速；它是源码级深度候选，收益是 relaxed gate 级别。",
            "- 不宣称所有 YUV direct 场景都更快；目前证据限定在当前 demo 视频、per-level tail、100 帧 gate。",
            "- 不宣称 AOR 能全面替代数学算子；它主要适合 DFL/softmax 微热区，默认 E2E 占比不足。",
            "",
            "## 10. 复现命令入口",
            "",
            "```bash",
            "PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/60_make_final_evidence_package.sh",
            "PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/64_audit_final_delivery.sh",
            "PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/212_run_perlevel_yuv_direct_video_gate.sh",
            "PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh",
            "PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/49_make_final_delivery.sh",
            "```",
            "",
            "## 11. 证据索引",
            "",
            table_line(["Section", "Artifact", "Status", "Role", "How to use"]),
            "|---|---|---|---|---|",
        ]
    )
    for row in evidence_rows:
        lines.append(
            table_line(
                [
                    row["section"],
                    f"`{row['artifact']}`",
                    row["status"],
                    row["role"],
                    row["how_to_use"],
                ]
            )
        )

    lines.extend(
        [
            "",
            "## 12. 后续写交付材料的最小闭环",
            "",
            "如果下一步直接开始撰写最终报告，最小证据闭环建议使用：",
            "",
            "- `public_dataset_accuracy.md`：证明公开标准精度。",
            "- `delivery_writing_blueprint.md`：把结论转换成报告/PPT/答辩 claim register。",
            "- `final_route_profiles.md`：证明最终路线和速度/精度取舍。",
            "- `core_innovation_comparison.md`：证明创新点不是单点 benchmark。",
            "- `perlevel_yuv_direct_video_output_100f.md`：证明视频链路优化可演示。",
            "- `winograd_n88_delivery_candidate.md`：证明源码级深度探索。",
            "- `final_delivery_audit.md`：证明交付证据齐全。",
            "",
            "## 13. 交付实验档案索引",
            "",
            f"- 交付档案索引：`{archive.get('outputs', {}).get('md', 'docs/report/experiment_archive_index.md')}`。",
            f"- 交付档案 CSV：`{archive.get('outputs', {}).get('csv', 'results/raw_csv/experiment_archive_index.csv')}`。",
            f"- 时间线 CSV：`{archive.get('outputs', {}).get('timeline_csv', 'results/raw_csv/experiment_timeline_index.csv')}`。",
            f"- 当前索引覆盖实验工件：`{archive.get('artifact_count', 'unknown')}` 个；阶段日志：`{archive.get('timeline_count', 'unknown')}` 条。",
            "",
            "这部分用于交付材料撰写时的追问追溯：如果正文中提到某条路线“尝试过但未进入主线”，可以到交付档案索引按分类找到对应报告、JSON 和 CSV。正文不建议直接塞入全部工件清单，附录或答辩备查即可。",
        ]
    )
    return lines


def main() -> None:
    args = parse_args()
    package = read_json(args.final_evidence_json)
    core = read_json(args.core_json)
    routes = read_json(args.route_json)
    audit = read_json(args.audit_json)
    archive = read_json(args.archive_json)
    pytorch_baseline = read_json(args.pytorch_baseline_json)
    val_rows = read_csv(args.val_csv)
    evidence_rows = build_evidence_index()

    report = {
        "timestamp": time.strftime("%F %T"),
        "inputs": {
            "final_evidence_json": args.final_evidence_json,
            "core_json": args.core_json,
            "route_json": args.route_json,
            "audit_json": args.audit_json,
            "val_csv": args.val_csv,
            "pytorch_baseline_json": args.pytorch_baseline_json,
        },
        "outputs": {
            "md": args.out_md,
            "json": args.out_json,
            "evidence_csv": args.evidence_csv,
            "archive_json": args.archive_json,
            "archive_md": args.archive_md,
            "archive_csv": args.archive_csv,
            "timeline_csv": args.timeline_csv,
        },
        "route_count": len(package.get("routes", [])),
        "innovation_count": len(package.get("innovations", [])),
        "rejected_count": len(package.get("rejected", [])),
        "evidence_count": len(evidence_rows),
        "audit_status": audit.get("status", "unknown"),
        "audit_passed": audit.get("passed_checks", 0),
        "audit_total": audit.get("total_checks", 0),
        "archive_artifact_count": archive.get("artifact_count", 0),
        "archive_timeline_count": archive.get("timeline_count", 0),
    }

    write_text(args.out_md, build_markdown(package, core, routes, audit, val_rows, evidence_rows, archive, pytorch_baseline))
    write_csv(args.evidence_csv, evidence_rows)
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"compendium md: {args.out_md}")
    print(f"compendium json: {args.out_json}")
    print(f"evidence csv: {args.evidence_csv}")


if __name__ == "__main__":
    main()

