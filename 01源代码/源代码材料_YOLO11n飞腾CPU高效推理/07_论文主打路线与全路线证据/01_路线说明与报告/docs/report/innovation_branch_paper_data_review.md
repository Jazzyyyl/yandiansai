# 创新分支论文数据审核表

更新时间：2026-06-18

## 1. 术语处理建议

“现场彩排执行卡”不是技术概念，更适合作为内部演示准备文档名。正式论文中建议改成“演示操作清单”“演示复现说明”或“现场演示检查表”。如果放在提交包清单里，可以写成“现场演示操作清单”；论文正文中不建议把它包装成创新点。

## 2. 可写入论文的数据

| 模块 | 关键数据 | 证据文件 | 建议写法 |
|---|---:|---|---|
| Center-aware DFL 中心设计 | traincenters 在 COCO val2017 full 上 mAP50-95 为 0.332643，相比 linear0_11 提升 0.001222 | `results/json/d3_direct_eval_traincenters_cocofull.json`；`docs/report/d3_centeraware_final_accuracy.md` | 可以写。强调“中心分布会影响解码精度，traincenters 是当前最稳的中心方案”。 |
| CenterAwareExport 导出一致性 | out0/tail301 匹配率 1.000000，Mean IoU 0.992776，类别不匹配 0 | `results/json/d3_centeraware_true_traincenters_tail301_consistency.json` | 可以写。适合证明“自定义 centers 真正进入部署图和 C++ tail 解码”。 |
| native tail decoder 飞腾端收益 | traincenters tensor 27.5628 -> 26.4437 ms，1.0423x；video 38.5620 -> 37.2636 ms，1.0348x | `results/json/d3_centeraware_true_traincenters_*_e2e*.json`；`docs/report/d3_center_deploy_matrix_next_gate.md` | 可以写。定位为“tail decoder 层面的端到端可测收益”，不要说成默认主线。 |
| RegMax10 精度恢复 | COCO500 mAP50-95 从 0.338142 恢复到 0.363107 | `results/json/d3_regmax10_v2_candidate_decision_coco500.json`；`results/json/d3_gpu_candidate_val_d3_regmax10_r10_train_like_kdv2_e5ft10_coco500.json` | 可以写。用于证明 Decode-Aware KD 对压缩检测头有效，但仍属于阶段性恢复。 |
| R7D2 Per-Level RegMax | COCO full img672 mAP50 0.536601，mAP50-95 0.372034 | `results/json/d3_r7_val_d3_perlevel_r7d1_full_dualteach_neck_detect_e2_best_distill_full_img672.json` | 可以写。建议写成“当前最佳自研结构候选”，同时说明未达到默认 640 路线 mAP50-95 0.390315。 |
| R7D2 multi-tail 飞腾收益 | img672 video 52.3565 -> 48.8254 ms，1.0723x；tensor 41.0894 -> 37.0608 ms，1.1087x | `results/json/r7d2_img672_out0_video_e2e_100f.json`；`results/json/r7d2_img672_multitail_video_e2e_100f.json`；`results/json/r7d2_img672_out0_tensor_e2e.json`；`results/json/r7d2_img672_multitail_tensor_e2e.json` | 可以写。适合支撑“per-level RegMax 与 multi-tail decoder 可以形成结构-部署联合收益”。 |
| AOR/AdvSIMD fast-math | AOR AdvSIMD exp 4.6998x；AOR sigmoid 2.0497x；DFL expectation 2.0202x，max abs error 0.000003 | `results/json/aor_fast_math_decode_gate.json`；`results/json/aor_fast_math_microbench.json`；`docs/report/aor_fast_math_stage3_summary.md` | 可以写，但必须限定为数学热区 microbench。 |
| AOR fast-math E2E | 常规 E2E 最好约 1.0070x，未稳定超过 1%；低阈值高候选场景有更明确信号 | `results/json/aor_fast_math_decode_gate.json`；`docs/report/aor_fast_math_stage3_summary.md` | 谨慎写。建议表述为“底层数学内核基础已建立，E2E 放大仍需与 batch tail / TopK / class scan 融合”。 |

## 3. 不建议夸大的点

- 不建议写“Decode-Aware DFL 已经替代默认路线”。当前默认交付路线仍应是 YOLO11n + NCNN FP32 + 640。
- 不建议把 AOR fast-math 写成已带来主线加速。它在 microbench 上很强，但常规 E2E 还没有稳定放大。
- 不建议把 R7D2 的 0.372034 mAP50-95 写成“精度达标主线”。它是强创新候选，但仍低于默认路线 0.390315。

## 4. 推荐写入论文的自然表述

在默认交付路线之外，本文保留了一条自研 Decode-Aware DFL 协同优化路线。该路线围绕 DFL 中心分布、导出图一致性和飞腾端 tail decoder 展开，已经证明三个事实：第一，自定义 DFL centers 可以通过 CenterAwareExport 进入 ONNX/NCNN 部署图；第二，native tail decoder 在飞腾端获得 3%-4% 的端到端收益；第三，per-level RegMax 与 Decode-Aware KD 能在保持可解释结构压缩的同时恢复部分 COCO 精度。该路线当前不替代默认交付方案，但为后续进一步结合 QAT、batch tail fusion 和 AArch64 fast-math 提供了明确的技术方向。

