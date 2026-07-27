# 提交展示总策略

## 1. 打动评审的主线

不要把作品讲成“换了一个推理框架所以更快”。评审最关心的是系统思维、技术深度、创新性和可复现。建议用一句话统领：

> 我们以 YOLO11n PyTorch FP32 为初始基线，在飞腾 CPU 上构建了一条从模型部署、运行时布局、源码级 kernel、视频链路到结构化检测头的系统优化路线，并用 COCO full 精度、飞腾端 E2E 性能和负结果消融证明每一步取舍。

## 1.1 正式口径锁定

- 模型主线：从基线、导出、部署、优化到演示，统一讲 `YOLO11n`。
- 基线口径：固定为 `YOLO11n PyTorch FP32`，飞腾 CPU 单图总耗时 `203.47 ms/image`，推理耗时 `190.67 ms/image`，吞吐 `4.91 FPS`。
- 优化叙事：不要讲成多模型横向比较，而是讲成同一个 YOLO11n 在飞腾 CPU 上逐层被改造成高效部署系统。
- 创新表达：主线收益讲“已验证可交付”，深层方向讲“具备继续放大的核心技术潜力”。

## 2. 评分标准对应策略

| 评分项 | 权重 | 我们的打法 | 要强调的证据 |
|---|---:|---|---|
| 技术论文 | 10 | 结构清晰：背景、基线、优化、实验、创新、展望；用统一表格管理每个优化步骤 | 技术报告草稿、claim register、证据索引 |
| 展示与功能完整性 | 30 | 现场先验证飞腾 CPU，再展示相同视频 baseline/优化 FPS 对比，最后展示复现脚本和输出视频 | 演示视频脚本、输出视频、final audit |
| 创新/创意 | 40 | 重点讲四层创新：飞腾感知运行时、真实视频链路、NCNN 源码级 kernel、训练-导出-底层解码一致的 DFL 检测头 | A/A2/I/H/结构化检测头报告 |
| 应用价值 | 20 | 强调无需专用加速卡，在国产 CPU 上可复现部署，适合边缘视频分析、国产化迁移 | COCO full、E2E 视频、源码包计划 |

## 3. 现场叙事节奏

1. 先亮出问题：YOLO11n PyTorch FP32 基线在飞腾 CPU 上单图约 203 ms，能跑但不够高效。
2. 再亮出结果：高精度 NCNN 640 路线 36.95 ms/frame，速度路线 28.68 ms/frame；视频输出链路仍有 1.0594x。
3. 然后讲为什么可信：COCO val2017 full、100 帧视频 E2E、native tensor gate、审计 pass。
4. 最后讲技术深度：Winograd-N88、YUV direct 和 per-level DFL 不是简单调参，而是进入框架源码、视频内存路径和检测头结构的深层优化入口。

## 4. 不要踩的坑

- 不把 no-output 视频数字和 output-video 数字混用。
- 不把 Winograd-N88 说成大幅加速；它是源码级深度和潜力方向。
- 不把 INT8、HardSwish 等失败路线包装成成功成果；它们应作为严谨取舍证据。
- 不做多模型横向叙事；正式材料从始至终只围绕 YOLO11n 单模型优化闭环展开。

## 5. 核心 claim 快速索引

| ID | Section | Claim | Numbers | Evidence |
|---|---|---|---|---|
| S1 | 开场主张 | 作品不是单一 benchmark，而是一条从 PyTorch 基线到部署、算子、视频链路和模型结构的系统优化路线。 | baseline 203.47 ms/image -> accuracy route 36.9476 ms/frame; speed route 28.6809 ms/frame | `results/json/model_select_yolo11n_pytorch.json; results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json; results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json` |
| S2 | 基线系统 | 初始基线固定为 YOLO11n PyTorch FP32，飞腾 CPU 上单图总耗时 200ms 级。 | total=203.47 ms/image; inference=190.67 ms/image; FPS=4.91 | `results/json/model_select_yolo11n_pytorch.json` |
| S3 | 最终路线 | 高精度路线采用 YOLO11n + NCNN FP32 + 640，COCO full 精度基本保持。 | mAP50=0.546427; mAP50-95=0.390315; 36.9476 ms/frame; 27.0654 FPS | `results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json` |
| S4 | Speed-Accuracy 权衡 | 速度优先路线采用 576 size-specific export，以有限精度损失换取明显吞吐提升。 | mAP50=0.531820; mAP50-95=0.378045; speedup=1.2882x | `results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json` |
| S5 | 主创新 1 | 飞腾感知 NCNN packing/layout 选择直接命中模型主耗时段。 | 49.5885 -> 36.4679 ms; 1.3598x | `results/json/ncnn_runtime_options_yolo11n_video_tensors.json` |
| S6 | 主创新 2 | native tensor E2E harness 消除 Python wrapper 噪声，让底层优化有可信门禁。 | 42.9375 -> 36.9476 ms; 1.1621x | `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json` |
| S7 | 底层创新潜力 | NCNN Winograd-N88 说明我们已进入推理框架源码级 kernel 路径，具备进一步做完整 Winograd/epilogue/cache 调优的潜力。 | 36.2638 -> 35.6807 ms; 1.0163x; exact output | `results/json/winograd_n88_delivery_candidate.json` |
| S8 | 视频链路创新 | YUV420p direct + per-level tail 让正式输出视频路径也保持端到端收益。 | 36.6881 -> 34.6322 ms; 1.0594x | `results/json/perlevel_yuv_direct_video_output_100f.json` |
| S9 | 负结果可信度 | INT8、HardSwish、FastSiLU、attention 等路线没有被包装成主成果，而是按统一 gate 保留为消融和边界。 | positive=7; rejected=6 | `results/json/final_evidence_package.json` |
| S10 | 正式叙事边界 | 正式提交材料从始至终围绕 YOLO11n 展开，不做多模型横向叙事；初始基线固定为 YOLO11n PyTorch FP32 的 200ms 级结果。 | YOLO11n PyTorch FP32 total=203.47 ms/image; inference=190.67 ms/image | `results/json/model_select_yolo11n_pytorch.json; docs/submission/submission_materials_audit.md` |

