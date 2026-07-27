# 赛题三提交材料梳理清单

生成时间：2026-06-19

## 1. 正式提交主材料

| 材料 | 当前状态 | 建议用途 | 当前文件 |
|---|---|---|---|
| 技术论文 PDF | 已有，已按模板格式修订 | 正式提交优先版本 | `dist/final_upload/赛题三_技术论文_YOLO11n飞腾CPU高效推理.pdf` |
| 技术论文 DOCX | 已有，作为可编辑备份 | 平台要求 Word 或后续改封面时使用 | `dist/final_upload/赛题三_技术论文_YOLO11n飞腾CPU高效推理.docx` |
| 演示 PPT | 已有 | 答辩展示 | `dist/final_upload/赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx` |
| 技术报告 PDF | 已有 | 若平台允许补充附件，可作为更详细证据链 | `dist/final_upload/赛题三_技术报告_YOLO11n飞腾CPU高效推理.pdf` |
| 技术报告 DOCX | 已有 | 技术报告可编辑备份 | `dist/final_upload/赛题三_技术报告_YOLO11n飞腾CPU高效推理.docx` |
| 演示视频 | 已有 | 展示优化前后检测效果和性能数字 | `dist/final_upload/demo_video_narrated_yolo11n_phytium_cpu.mp4` |
| 优化前后对比视频矩阵 | 已有，3 个公开视频场景 | 答辩中可任选 1-3 段展示优化前后差异 | `dist/final_upload/comparison_videos/` |
| 源码与证据包 ZIP | 已有，但需重新打包 | 提交源码、脚本、模型说明、JSON/CSV 证据 | `dist/final_upload/submission_package_yolo11n_phytium_cpu.zip` |

## 2. 源码包需要包含的内容

| 类别 | 应包含内容 | 作用 |
|---|---|---|
| 源码 | `src/`、关键 `scripts/`、NCNN/runner 接入脚本 | 证明优化可复现 |
| 一键运行脚本 | 环境检查、精度验证、性能验证、视频 demo 命令 | 让评委或队员快速复现 |
| 模型与配置说明 | YOLO11n PyTorch、ONNX、NCNN 路线说明；不建议放过大的 COCO 数据集 | 说明模型来源和部署格式 |
| 结果证据 | `results/json/`、`results/raw_csv/` 中 final/route/coco/open_video/evidence 相关文件 | 支撑论文和 PPT 中的数字 |
| 文档 | README、最终上传清单、复现实验说明、环境说明 | 降低评审阅读和复现成本 |
| 演示资产 | 视频输入/输出样例、截图、对比数据 | 支撑展示效果 |

## 3. 论文与 PPT 中提到的关键证据材料

| 证据 | 当前文件/来源 | 用于支撑 |
|---|---|---|
| PyTorch 基线 | `results/json/model_select_yolo11n_pytorch.json`、`results/json/val_coco_val2017_full_yolo11n_pt.json` | baseline 203.47 ms/image，COCO full mAP |
| 高精度默认路线 | `results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json` | 640 默认路线精度与速度 |
| 速度优先路线 | `results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json` | 576 速度档 |
| 路线总表 | `results/raw_csv/final_route_comparison.csv` | 主路线对比 |
| 创新矩阵 | `results/raw_csv/final_innovation_matrix.csv` | 创新点与单项收益 |
| 负结果消融 | `results/raw_csv/final_rejected_candidates.csv` | 证明取舍严谨 |
| 视频对比 | `results/json/open_video_hanoi_yolo11n_pytorch_baseline.json`、`results/json/open_video_hanoi_yolo11n_ncnn640_optimized.json`、对应 CSV | 优化前后视频效果与实时数据 |
| 多场景视频对比 | `results/json/open_video_comparison_matrix.json`、`results/raw_csv/open_video_comparison_matrix.csv` | 3 个公开视频场景的优化前后对照 |
| 最终证据包索引 | `results/json/final_evidence_package.json` | 数字回溯总入口 |
| 上传包 QA | `dist/final_upload/final_upload_package_qa.json`、`dist/final_upload/FINAL_UPLOAD_PACKAGE_QA.md` | 提交前检查 |

## 4. 答辩与现场辅助材料

| 材料 | 当前状态 | 文件 |
|---|---|---|
| 最终上传清单 | 已有 | `dist/final_upload/FINAL_UPLOAD_MANIFEST.md` |
| 答辩一页卡 | 已有 | `dist/final_upload/FINAL_DEFENSE_ONE_PAGE_CARD.md` |
| 评委打分作战图 | 已有 | `dist/final_upload/JUDGE_SCORE_ATTACK_MAP.md` |
| 彩排执行卡 | 已有，建议改名为“答辩彩排流程卡” | `dist/final_upload/REHEARSAL_EXECUTION_CARD.md` |
| 现场 demo runbook | 已有 | `docs/submission/09_live_demo_runbook.md` |
| PPT 逐页讲稿 | 已有 | `docs/submission/10_ppt_talk_track.md` |
| 高频问答 | 已有 | `docs/submission/11_defense_qna_bank.md` |
| 压力测试问答 | 已有 | `docs/submission/12_defense_pressure_test.md` |
| SSH 隧道探测报告 | 已有 | `dist/final_upload/SUNLOGIN_SSH_TUNNEL_PROBE_REPORT.md` |

## 5. 当前风险与待办

1. `submission_package_yolo11n_phytium_cpu.zip` 生成时间早于最新版技术论文，包内仍是旧论文，需要重新打包。
2. 论文封面中的参赛单位、队伍名称、指导老师、参赛队员仍需填写真实信息。
3. PPT 生成时间早于最新版论文，若论文里新增或调整了关键数字，PPT 需要做一次同步检查。
4. 技术报告是补充材料，不一定是平台必交项；若平台附件数量有限，优先级应低于论文、PPT、视频、源码包。
5. 现场展示不应依赖重新跑 COCO full，应使用已保存 JSON/CSV 和短 gate 脚本。

## 6. 建议最终提交顺序

1. 技术论文 PDF。
2. 技术论文 DOCX。
3. 演示 PPTX。
4. 演示视频 MP4。
5. 源码与证据 ZIP。
6. 技术报告 PDF/DOCX，若平台允许作为补充附件再上传。

