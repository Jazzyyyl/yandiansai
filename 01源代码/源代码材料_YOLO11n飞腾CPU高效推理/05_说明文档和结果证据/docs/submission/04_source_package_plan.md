# 源代码提交包计划

正式提交包采用“精选材料 + 可追溯原始结果”的方式组织。报告和答辩只围绕 YOLO11n 主线展开；历史研发记录可在内部保留，但不建议作为正式正文材料直接提交。

## 1. 建议提交目录

| 目录/文件 | 内容 | 提交目的 |
|---|---|---|
| `src/` | Python/C++ 分析、验证、推理、NCNN runner 相关源码 | 基线与优化源码 |
| `scripts/` | 环境、验证、benchmark、final evidence、submission material 脚本 | 可复现入口 |
| `models/` | YOLO11n 原始、ONNX、NCNN、size-specific、结构探索模型 | 模型权重/导出结果 |
| `docs/submission/evidence_clean/` | 已清洗的最终证据、路线画像、创新对比、核心优化报告 | 技术报告证据白名单 |
| `docs/submission/` | 本次生成的正式提交材料底稿 | 提交材料写作入口 |
| `results/json/` | 结构化实验结果 | 机器可追溯证据 |
| `results/raw_csv/` | CSV 指标矩阵和 claim register | 表格和审计 |
| `results/figures/final_evidence/` | 最终图表 | 报告/PPT 图 |
| `videos/input/`, `videos/output/` | 演示输入和输出视频 | 演示材料 |

## 2. 正式报告证据白名单

建议正式报告/PPT 优先引用以下文件，避免把历史探索材料直接放进主叙事：

| 文件 | 用途 |
|---|---|
| `docs/submission/evidence_clean/final_evidence_package.md` | 最终路线、正结果、负结果总证据 |
| `docs/submission/evidence_clean/final_route_profiles.md` | 640 高精度与 576 速度路线画像 |
| `docs/submission/evidence_clean/core_innovation_comparison.md` | 核心创新对比 |
| `docs/submission/evidence_clean/optimization_experiment_compendium.md` | 优化路线总整理 |
| `docs/submission/evidence_clean/winograd_n88_delivery_candidate.md` | NCNN 源码级 Winograd-N88 候选 |
| `docs/submission/evidence_clean/winograd_e2e_gap_analysis.md` | microbench 与 E2E 差异分析 |
| `docs/submission/evidence_clean/d3_direction3_structure_innovation.md` | 模型结构创新研究脉络 |
| `docs/submission/evidence_clean/d3_perlevel_precision_recovery_final.md` | per-level RegMax 精度恢复与边界 |
| `docs/submission/evidence_clean/phytium_accel_suite_applicability_after_fix_remote.md` | 飞腾加速库适配分析 |
| `docs/submission/evidence_clean/materials_completion_audit.md` | 材料完整性审计 |

不建议把早期 smoke、临时基线、历史模型对比文档放入正式报告正文；如确需保留，应放在 `archive/` 或“内部研发记录”中，不作为评审主证据。

## 3. 最小复现命令

```bash
cd /path/to/phytium_vision_turbo
export PYTHON_BIN=/path/to/project_venv/bin/python
$PYTHON_BIN src/analysis/submission_materials_builder.py
bash scripts/60_make_final_evidence_package.sh
bash scripts/64_audit_final_delivery.sh
bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh
```

## 4. 打包前检查

- 删除临时 `.local_check` 文件。
- 确认正式材料只保留 YOLO11n 单模型主线表述。
- 确认提交报告和 PPT 的 baseline 均写为 YOLO11n PyTorch FP32，约 203.47 ms/image。
- 确认正式证据只引用白名单报告或 YOLO11n 相关 JSON/CSV。
- 确认视频、模型和结果 JSON 路径能在 README 中找到。
- 确认模型权重大小可接受；如果提交平台限制体积，需要单独写下载/校验说明。
- 确认现场机器能够运行 `lscpu`、`ffmpeg`、`python`、NCNN runner。

