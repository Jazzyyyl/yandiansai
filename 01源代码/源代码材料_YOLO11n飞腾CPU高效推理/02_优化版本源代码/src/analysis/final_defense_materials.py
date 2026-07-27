from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final competition defense materials")
    parser.add_argument("--evidence-json", default="results/json/final_evidence_package.json")
    parser.add_argument("--brief-md", default="docs/report/final_competition_brief.md")
    parser.add_argument("--qna-md", default="docs/report/final_defense_qna.md")
    parser.add_argument("--slides-md", default="docs/report/final_ppt_outline.md")
    parser.add_argument("--claims-csv", default="results/raw_csv/final_defense_key_claims.csv")
    parser.add_argument("--out-json", default="results/json/final_defense_materials.json")
    return parser.parse_args()


def read_json(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def route(package: Dict[str, Any], profile: str) -> Dict[str, Any]:
    return next((row for row in package.get("routes", []) if row.get("profile") == profile), {})


def innovation(package: Dict[str, Any], item_id: str) -> Dict[str, Any]:
    return next((row for row in package.get("innovations", []) if row.get("id") == item_id), {})


def rejected(package: Dict[str, Any], item_id: str) -> Dict[str, Any]:
    return next((row for row in package.get("rejected", []) if row.get("id") == item_id), {})


def value(row: Dict[str, Any], key: str, default: str = "") -> str:
    out = row.get(key, default)
    return default if out is None else str(out)


def write_text(path: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_claims(package: Dict[str, Any]) -> List[Dict[str, str]]:
    acc = route(package, "accuracy_profile")
    speed = route(package, "speed_profile")
    pack = innovation(package, "A")
    pack_real = innovation(package, "A-real")
    native = innovation(package, "A2")
    size = innovation(package, "G")
    wino = innovation(package, "H")
    yuv = innovation(package, "I")
    yuv_output = innovation(package, "I-output")
    hard = rejected(package, "B2")
    fast = rejected(package, "B3")
    full_int8 = rejected(package, "F")
    mixed = rejected(package, "F3")
    attn = rejected(package, "C")

    return [
        {
            "claim_id": "C1",
            "claim": "最终高精度路线采用 YOLO11n + NCNN FP32 + 640。",
            "metric": f"COCO val2017 full mAP50 {value(acc, 'map50')}, mAP50-95 {value(acc, 'map5095')}, native {value(acc, 'native_ms_frame')} ms/frame。",
            "evidence": value(acc, "evidence_json"),
        },
        {
            "claim_id": "C2",
            "claim": "速度优先路线采用 YOLO11n + NCNN FP32 + 576 专用导出。",
            "metric": f"COCO val2017 full mAP50 {value(speed, 'map50')}, native {value(speed, 'native_ms_frame')} ms/frame, speedup {value(speed, 'speedup_vs_accuracy_profile')}x。",
            "evidence": value(speed, "evidence_json"),
        },
        {
            "claim_id": "C3",
            "claim": "飞腾感知 NCNN packing/layout 是第一条核心工程创新。",
            "metric": f"{value(pack, 'baseline_ms')} ms/frame -> {value(pack, 'optimized_ms')} ms/frame, speedup {value(pack, 'speedup')}x。",
            "evidence": value(pack, "evidence"),
        },
        {
            "claim_id": "C4",
            "claim": "packing/layout 在真实 COCO 图像 tensor 上得到一致验证。",
            "metric": f"{value(pack_real, 'baseline_ms')} ms/img -> {value(pack_real, 'optimized_ms')} ms/img, speedup {value(pack_real, 'speedup')}x。",
            "evidence": value(pack_real, "evidence"),
        },
        {
            "claim_id": "C5",
            "claim": "native tensor E2E harness 剥离 Python wrapper 干扰，用于验证底层收益。",
            "metric": f"{value(native, 'baseline_ms')} ms/frame -> {value(native, 'optimized_ms')} ms/frame, speedup {value(native, 'speedup')}x。",
            "evidence": value(native, "evidence"),
        },
        {
            "claim_id": "C6",
            "claim": "576 专用导出是可交付的速度优先策略，不是简单 resize。",
            "metric": f"full COCO mAP50 loss {value(size, 'map50_loss')}, native speedup {value(size, 'speedup')}x。",
            "evidence": value(size, "evidence"),
        },
        {
            "claim_id": "C7",
            "claim": "per-level tail + YUV420p direct 构成当前最强视频链路组合优化。",
            "metric": f"{value(yuv, 'baseline_ms')} ms/frame -> {value(yuv, 'optimized_ms')} ms/frame, speedup {value(yuv, 'speedup')}x。",
            "evidence": value(yuv, "evidence"),
        },
        {
            "claim_id": "C8",
            "claim": "YUV direct 已从 benchmark-only 推进到可画框、可编码的正式演示路径。",
            "metric": f"{value(yuv_output, 'baseline_ms')} ms/frame -> {value(yuv_output, 'optimized_ms')} ms/frame, speedup {value(yuv_output, 'speedup')}x。",
            "evidence": value(yuv_output, "evidence"),
        },
        {
            "claim_id": "C9",
            "claim": "Winograd-N88 是源码级 NCNN 热分支优化候选。",
            "metric": f"{value(wino, 'baseline_ms')} ms/frame -> {value(wino, 'optimized_ms')} ms/frame, speedup {value(wino, 'speedup')}x，输出完全一致。",
            "evidence": value(wino, "evidence"),
        },
        {
            "claim_id": "C10",
            "claim": "HardSwish 与 FastSiLU-LUT 是有价值的负结果，未进入最终路线。",
            "metric": f"HardSwish speedup {value(hard, 'speedup')}x, {value(hard, 'accuracy_signal')}；FastSiLU-LUT speedup {value(fast, 'speedup')}x, {value(fast, 'accuracy_signal')}。",
            "evidence": f"{value(hard, 'evidence')}; {value(fast, 'evidence')}",
        },
        {
            "claim_id": "C11",
            "claim": "INT8 未进入最终路线，因为 full INT8 与 protected mixed-INT8 均未同时满足速度和输出稳定性。",
            "metric": f"full INT8 speedup {value(full_int8, 'speedup')}x；mixed INT8 speedup {value(mixed, 'speedup')}x。",
            "evidence": f"{value(full_int8, 'evidence')}; {value(mixed, 'evidence')}",
        },
        {
            "claim_id": "C12",
            "claim": "Attention/C2PSA 无训练消融不值得升级为主路线。",
            "metric": f"speedup {value(attn, 'speedup')}x, {value(attn, 'accuracy_signal')}。",
            "evidence": value(attn, "evidence"),
        },
    ]


def write_claims_csv(path: str, claims: List[Dict[str, str]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["claim_id", "claim", "metric", "evidence"])
        writer.writeheader()
        writer.writerows(claims)


def build_brief(package: Dict[str, Any], claims: List[Dict[str, str]]) -> List[str]:
    acc = route(package, "accuracy_profile")
    speed = route(package, "speed_profile")
    pack = innovation(package, "A")
    pack_real = innovation(package, "A-real")
    native = innovation(package, "A2")
    size = innovation(package, "G")
    wino = innovation(package, "H")
    yuv = innovation(package, "I")
    yuv_output = innovation(package, "I-output")
    rejected_rows = [rejected(package, item) for item in ["B2", "B3", "F", "F3", "C", "A3"]]

    lines = [
        "# 最终比赛报告简版",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        "## 1. 任务目标",
        "",
        "赛题要求在飞腾 CPU 平台上实现智能模型高效推理，并在可接受精度损失下提升吞吐。本项目选择 YOLO11n 作为主模型，使用 COCO val2017 full 作为公开标准精度依据，并用飞腾 D3000 上的 native tensor E2E 与视频端到端测试作为性能依据。",
        "",
        "## 2. 最终路线",
        "",
        "| 路线 | 用途 | COCO mAP50 | COCO mAP50-95 | Native ms/frame | Native FPS | 结论 |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| YOLO11n + NCNN FP32 + 640 | 高精度默认路线 | {value(acc, 'map50')} | {value(acc, 'map5095')} | {value(acc, 'native_ms_frame')} | {value(acc, 'native_fps')} | 最终稳妥路线 |",
        f"| YOLO11n + NCNN FP32 + 576 专用导出 | 速度优先路线 | {value(speed, 'map50')} | {value(speed, 'map5095')} | {value(speed, 'native_ms_frame')} | {value(speed, 'native_fps')} | 速度优先候选 |",
        "",
        "## 3. 核心创新点",
        "",
        "### 3.1 飞腾感知 NCNN packing/layout 选择",
        "",
        f"在 100 帧视频 tensor 的模型执行段，packing=false 最优为 `{value(pack, 'baseline_ms')}` ms/frame，packing=true 最优为 `{value(pack, 'optimized_ms')}` ms/frame，速度提升 `{value(pack, 'speedup')}x`。该优化不改变模型权重和输出语义，属于面向飞腾 aarch64 CPU 的运行时布局选择。",
        "",
        f"在真实 COCO 预处理 tensor 上也得到一致结论：`{value(pack_real, 'baseline_ms')}` ms/img 到 `{value(pack_real, 'optimized_ms')}` ms/img，速度提升 `{value(pack_real, 'speedup')}x`。",
        "",
        "### 3.2 Native tensor E2E 测量闭环",
        "",
        f"为排除 Python/Ultralytics wrapper 对底层优化判断的干扰，项目实现 native NCNN tensor E2E 测量路径。wrapper baseline 为 `{value(native, 'baseline_ms')}` ms/frame，native 路径为 `{value(native, 'optimized_ms')}` ms/frame，速度提升 `{value(native, 'speedup')}x`。该路径覆盖 NCNN 推理、YOLO decode 和 NMS，是后续底层算子实验的统一门禁。",
        "",
        "### 3.3 576 size-specific NCNN 导出策略",
        "",
        f"固定 640 导出的模型直接改输入尺寸会导致不稳定，因此采用按 576 重新导出 NCNN 模型的策略。576 专用导出相对 640 的 full COCO mAP50 损失为 `{value(size, 'map50_loss')}`，native tensor E2E 速度提升 `{value(size, 'speedup')}x`，形成可交付的速度优先路线。",
        "",
        "### 3.4 Per-level tail + YUV420p direct 视频链路组合优化",
        "",
        f"该方案把方向三的 per-level RegMax fast tail decoder 与方向二的 FFmpeg linked YUV420p direct NEON/OMP 预处理路径组合起来。no-draw/no-output gate 中，端到端从 `{value(yuv, 'baseline_ms')}` ms/frame 降到 `{value(yuv, 'optimized_ms')}` ms/frame，速度提升 `{value(yuv, 'speedup')}x`。",
        "",
        f"进一步地，YUV direct 已支持正式输出视频：当开启画框和编码时，baseline 为 `{value(yuv_output, 'baseline_ms')}` ms/frame，candidate 为 `{value(yuv_output, 'optimized_ms')}` ms/frame，仍有 `{value(yuv_output, 'speedup')}x` 端到端收益。这说明它不只是 microbench 路径，而是可演示、可交付的视频链路优化。",
        "",
        "### 3.5 Winograd-N88 源码级热分支优化",
        "",
        f"N88 方案修改 NCNN Winograd63 热分支，组合 blocked input-pack、pack8 interior output fast path 与 `TILE_N=88` 调度。Tensor replay 从 `{value(wino, 'baseline_ms')}` ms/frame 降到 `{value(wino, 'optimized_ms')}` ms/frame，速度提升 `{value(wino, 'speedup')}x`；输出完全一致，因此不引入 mAP 损失。该方案按 relaxed industrial gate 进入方向一主干候选。",
        "",
        "## 4. 负结果与边界",
        "",
        "| 路线 | 现象 | 决策 |",
        "|---|---|---|",
    ]
    for row in rejected_rows:
        lines.append(
            f"| {value(row, 'name')} | speedup {value(row, 'speedup')}x；{value(row, 'accuracy_signal')} | {value(row, 'decision')} |"
        )
    lines.extend(
        [
            "",
            "## 5. 复现入口",
            "",
            "```bash",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/60_make_final_evidence_package.sh",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/61_make_final_defense_materials.sh",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/212_run_perlevel_yuv_direct_video_gate.sh",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh",
            "PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/209_build_ncnn_winograd_n88_candidate.sh",
            "```",
            "",
            "## 6. 关键证据索引",
            "",
        ]
    )
    lines.extend([f"- {row['claim_id']}: `{row['evidence']}`" for row in claims])
    return lines


def build_qna(package: Dict[str, Any], claims: List[Dict[str, str]]) -> List[str]:
    acc = route(package, "accuracy_profile")
    speed = route(package, "speed_profile")
    pack = innovation(package, "A")
    size = innovation(package, "G")
    wino = innovation(package, "H")
    yuv = innovation(package, "I")
    yuv_output = innovation(package, "I-output")
    hard = rejected(package, "B2")
    fast = rejected(package, "B3")
    full_int8 = rejected(package, "F")
    mixed = rejected(package, "F3")
    attn = rejected(package, "C")

    lines = [
        "# 最终答辩问答准备",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        "## Q1：为什么选择 YOLO11n，而不是继续 非主线候选模型？",
        "",
        "YOLO11n 在 COCO 精度、NCNN 导出、端到端视频和 native tensor E2E 上形成了更完整的证据链。非主线候选模型 保留为备选小模型，但最终主路线以 YOLO11n NCNN FP32 为准。",
        "",
        "## Q2：为什么使用 COCO val2017 作为最终精度依据？",
        "",
        "赛题未限定业务真实场景，并允许使用公开标准数据集。COCO val2017 full 5000 张是公开、标准、可复现的目标检测验证集；COCO subset-500/subset-1000 用作迭代门禁，COCO8 和 demo 视频只做 smoke test。",
        "",
        "## Q3：最终默认路线是什么？",
        "",
        f"默认高精度路线是 `YOLO11n + NCNN FP32 + 640`，full COCO mAP50 为 `{value(acc, 'map50')}`，mAP50-95 为 `{value(acc, 'map5095')}`，native tensor E2E 为 `{value(acc, 'native_ms_frame')}` ms/frame。速度优先路线是 `YOLO11n + NCNN FP32 + 576 专用导出`，mAP50 为 `{value(speed, 'map50')}`，native tensor E2E 为 `{value(speed, 'native_ms_frame')}` ms/frame。",
        "",
        "## Q4：核心创新不只是换成 NCNN 吗？",
        "",
        f"不是。换后端只是基础路线。核心创新包括飞腾感知 packing/layout、native tensor E2E 闭环、576 专用导出、per-level tail + YUV420p direct 视频链路组合，以及 Winograd-N88 源码级热分支优化。packing/layout 在视频 tensor 段从 `{value(pack, 'baseline_ms')}` ms/frame 降到 `{value(pack, 'optimized_ms')}` ms/frame，提升 `{value(pack, 'speedup')}x`。",
        "",
        "## Q5：576 路线为什么算技术策略？",
        "",
        f"它不是把固定 640 模型强行 resize，而是按 576 重新导出 NCNN 模型，并通过 full COCO 与 E2E 双门禁。full COCO mAP50 loss 为 `{value(size, 'map50_loss')}`，native speedup 为 `{value(size, 'speedup')}x`，说明这是模型导出形态、输入尺寸和飞腾 CPU 吞吐之间的协同优化。",
        "",
        "## Q6：YUV direct 视频链路优化解决了什么问题？",
        "",
        f"它绕开 pipe/BGR/CHW 物化链路，把 FFmpeg linked YUV420p 解码帧直接采样成 NCNN 输入 tensor，并与 per-level tail fast decoder 组合。no-output gate 从 `{value(yuv, 'baseline_ms')}` ms/frame 降到 `{value(yuv, 'optimized_ms')}` ms/frame，提升 `{value(yuv, 'speedup')}x`。",
        "",
        "## Q7：YUV direct 只是 benchmark 吗？",
        "",
        f"不是。我们已经实现 output-video 路径：推理继续走 YUV direct tensor，只有在需要画框/编码时才从同一 AVFrame 额外 materialize BGR 帧。draw+encode gate 从 `{value(yuv_output, 'baseline_ms')}` ms/frame 降到 `{value(yuv_output, 'optimized_ms')}` ms/frame，仍提升 `{value(yuv_output, 'speedup')}x`，并生成 100 帧 MP4 证据。",
        "",
        "## Q8：Winograd-N88 的技术含量在哪里？",
        "",
        f"它是 NCNN 源码级热分支优化，不是参数调优。我们定位了 Winograd63 热分支，将 blocked input-pack、pack8 output fast path 和 `TILE_N=88` 组合起来，使 tensor replay 从 `{value(wino, 'baseline_ms')}` ms/frame 降到 `{value(wino, 'optimized_ms')}` ms/frame，speedup `{value(wino, 'speedup')}x`，并保持输出完全一致。",
        "",
        "## Q9：为什么 INT8 没有作为最终路线？",
        "",
        f"full NCNN INT8 的速度只有 FP32 的 `{value(full_int8, 'speedup')}x`，且 mean candidates 明显下降；protected mixed-INT8 最好也只有 `{value(mixed, 'speedup')}x`。当前图级量化路径中，量化/反量化和边界调度开销超过了局部 int8 Conv 的收益。",
        "",
        "## Q10：为什么 HardSwish 和 FastSiLU-LUT 不进入最终路线？",
        "",
        f"HardSwish 有速度收益，但 `{value(hard, 'accuracy_signal')}`，精度损失过大。FastSiLU-LUT 的 `{value(fast, 'accuracy_signal')}`，但 native E2E speedup 只有 `{value(fast, 'speedup')}x`，说明当前 LUT kernel 没有形成实际吞吐收益。",
        "",
        "## Q11：Attention/C2PSA 无训练消融为什么不继续主推？",
        "",
        f"该方向的速度下界不足，当前结果为 speedup `{value(attn, 'speedup')}x`，且 `{value(attn, 'accuracy_signal')}`。没有训练参与时，结构消融更适合作为负结果和后续研究方向，而不适合作为最终交付路线。",
        "",
        "## Q12：如何保证每个结论可追溯？",
        "",
        "所有主张都写入 `results/json/final_evidence_package.json`、`results/raw_csv/final_*.csv` 和 `docs/report/final_evidence_package.md`。答辩时可以从每个表格单元回溯到原始 JSON、CSV、脚本命令和生成时间。",
        "",
        "## Key Claims",
        "",
    ]
    for row in claims:
        lines.append(f"- {row['claim_id']}: {row['claim']} {row['metric']} 证据：`{row['evidence']}`")
    return lines


def build_slides(package: Dict[str, Any]) -> List[str]:
    acc = route(package, "accuracy_profile")
    speed = route(package, "speed_profile")
    pack = innovation(package, "A")
    native = innovation(package, "A2")
    size = innovation(package, "G")
    wino = innovation(package, "H")
    yuv = innovation(package, "I")
    yuv_output = innovation(package, "I-output")
    full_int8 = rejected(package, "F")

    return [
        "# 最终答辩 PPT 页纲",
        "",
        f"生成时间：{time.strftime('%F %T')}",
        "",
        "## 1. 题目与目标",
        "- 题目：飞腾 CPU 平台智能模型高效推理",
        "- 目标：在可接受精度损失下提升 YOLO 推理吞吐",
        "- 约束：核心 AI 计算在飞腾 CPU 上完成",
        "",
        "## 2. 评价口径与硬件环境",
        "- 平台：Phytium D3000 EN8-C，aarch64，8 核",
        "- 精度：COCO val2017 full",
        "- 性能：图片推理、100 帧视频、native tensor E2E",
        "",
        "## 3. 基线到最终路线",
        "- PyTorch baseline",
        "- ONNX Runtime CPU",
        "- NCNN CPU",
        "- 最终路线：YOLO11n NCNN FP32",
        "",
        "## 4. 最终路线结果",
        f"- 640 高精度：mAP50 {value(acc, 'map50')}，mAP50-95 {value(acc, 'map5095')}，native {value(acc, 'native_ms_frame')} ms/frame",
        f"- 576 速度优先：mAP50 {value(speed, 'map50')}，mAP50-95 {value(speed, 'map5095')}，native {value(speed, 'native_ms_frame')} ms/frame",
        "- 图：`results/figures/final_evidence/final_route_latency.png`",
        "",
        "## 5. 创新点一：飞腾感知 NCNN packing/layout",
        f"- video tensor：{value(pack, 'baseline_ms')} ms/frame -> {value(pack, 'optimized_ms')} ms/frame",
        f"- speedup：{value(pack, 'speedup')}x",
        "- 不改变模型权重，不引入 mAP 损失",
        "- 图：`results/figures/final_evidence/innovation_speedup.png`",
        "",
        "## 6. 创新点二：native tensor E2E 测量闭环",
        f"- wrapper baseline：{value(native, 'baseline_ms')} ms/frame",
        f"- native tensor E2E：{value(native, 'optimized_ms')} ms/frame",
        f"- speedup：{value(native, 'speedup')}x",
        "- 作用：排除 wrapper 干扰，验证底层优化是否真实有效",
        "",
        "## 7. 创新点三：576 size-specific export",
        "- 固定 640 导出直接改尺寸会失败",
        "- 重新导出 576 NCNN 模型，进入 full COCO 和 E2E 双门禁",
        f"- full COCO mAP50 loss：{value(size, 'map50_loss')}",
        f"- native E2E speedup：{value(size, 'speedup')}x",
        "",
        "## 8. 创新点四：per-level tail + YUV420p direct 视频链路",
        f"- no-output gate：{value(yuv, 'baseline_ms')} -> {value(yuv, 'optimized_ms')} ms/frame，speedup {value(yuv, 'speedup')}x",
        f"- output-video gate：{value(yuv_output, 'baseline_ms')} -> {value(yuv_output, 'optimized_ms')} ms/frame，speedup {value(yuv_output, 'speedup')}x",
        "- 证明它已从 benchmark-only 推进到可演示的视频输出路径",
        "",
        "## 9. 创新点五：Winograd-N88 源码级热分支",
        "- NCNN Winograd63 热分支源码级优化",
        "- blocked input-pack + pack8 output fast path + TILE_N=88",
        f"- tensor replay：{value(wino, 'baseline_ms')} ms/frame -> {value(wino, 'optimized_ms')} ms/frame",
        f"- speedup：{value(wino, 'speedup')}x，输出完全一致",
        "",
        "## 10. 负结果与取舍",
        f"- INT8：full INT8 speedup {value(full_int8, 'speedup')}x，未进入最终路线",
        "- HardSwish：速度有收益，精度损失过大",
        "- FastSiLU-LUT：误差低，但 kernel 无速度收益",
        "- Attention 消融：速度下界不足",
        "- 图：`results/figures/final_evidence/rejected_candidate_speedup.png`",
        "",
        "## 11. 演示材料",
        "- 输入视频：`videos/input/contest_desc_demo_150.mp4`",
        "- baseline 输出：`videos/output/perlevel_yuv_direct_video_output_100f_baseline.mp4`",
        "- candidate 输出：`videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4`",
        "- 复现脚本：`scripts/213_run_perlevel_yuv_direct_video_output_gate.sh`",
        "",
        "## 12. 可复现证据链与总结",
        "- `docs/report/final_evidence_package.md`",
        "- `results/json/final_evidence_package.json`",
        "- `results/raw_csv/final_*.csv`",
        "- `docs/report/final_delivery_audit.md`",
        "- 结论：高精度路线、速度优先路线、视频链路优化、源码级候选与负结果边界均可复现",
    ]


def main() -> None:
    args = parse_args()
    package = read_json(args.evidence_json)
    claims = build_claims(package)
    write_claims_csv(args.claims_csv, claims)
    write_text(args.brief_md, build_brief(package, claims))
    write_text(args.qna_md, build_qna(package, claims))
    write_text(args.slides_md, build_slides(package))

    out = {
        "timestamp": time.strftime("%F %T"),
        "source_evidence": args.evidence_json,
        "outputs": {
            "brief_md": args.brief_md,
            "qna_md": args.qna_md,
            "slides_md": args.slides_md,
            "claims_csv": args.claims_csv,
        },
        "claims": claims,
    }
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"final defense brief: {args.brief_md}")
    print(f"final defense qna: {args.qna_md}")
    print(f"final defense slides: {args.slides_md}")
    print(f"final defense claims csv: {args.claims_csv}")
    print(f"final defense json: {args.out_json}")


if __name__ == "__main__":
    main()

