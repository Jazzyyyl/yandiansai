# 技术报告草稿：飞腾 CPU 平台 YOLO11n 智能模型高效推理优化

## 摘要

本作品面向“智能模型高效推理”赛题，在飞腾 CPU 平台上选择业界主流目标检测模型 YOLO11n，围绕模型部署、推理引擎、底层算子、视频链路和检测头结构开展系统优化。初始基线为 YOLO11n PyTorch FP32，单图总耗时约 `203.47` ms/image。最终形成双路线：高精度路线 `YOLO11n + NCNN FP32 + 640`，COCO val2017 full mAP50 为 `0.546427`、mAP50-95 为 `0.390315`，飞腾端 native E2E 为 `36.9476` ms/frame；速度优先路线 `YOLO11n + NCNN FP32 + 576 size-specific export`，native E2E 为 `28.6809` ms/frame，相对 640 路线速度提升 `1.2882x`。

正式提交口径中，模型主线从基线、导出、部署、底层优化到演示均统一为 YOLO11n。本文不做多模型横向叙事，而是聚焦同一个 YOLO11n 在飞腾 CPU 上如何从 PyTorch 200ms 级基线逐层优化为可交付的高效推理系统。

## 1. 背景和意义

CPU 平台上的智能模型推理常常面临两个矛盾：一方面，国产化和边缘部署场景希望尽量减少对专用加速卡的依赖；另一方面，通用 CPU 上的 PyTorch eager 推理通常吞吐较低。赛题要求在飞腾 CPU 上完成核心 AI 计算，因此优化重点不是简单调用 GPU/NPU，而是在 CPU 侧建立可复现、可解释、可部署的高效推理路径。

本作品的意义在于：

- 给出从 `能跑` 到 `高效` 的完整工程路线，而不是单点调参。
- 以公开标准数据集 COCO val2017 full 验证精度，避免只用演示视频证明效果。
- 保留正结果和负结果，说明每条路线为何进入或退出最终方案。
- 深入到 NCNN 源码级 kernel、视频 YUV 数据链路和 DFL 检测头结构，为后续进一步创新留下清晰方向。

## 2. 基线系统

### 2.1 硬件和软件环境

| 项目 | 配置 |
|---|---|
| 主机 | `thtf-pc` |
| CPU | `Phytium D3000 EN8-C` |
| 架构 | `aarch64` |
| CPU 逻辑核心 | `8` |
| 每核心线程 | `1` |
| 操作系统 | `Kylin V10 SP1` |
| 内核 | `Linux thtf-pc 5.4.18-116-generic #105oemtff870t3m50u SMP Wed Nov 13 04:17:26 CET 2024 aarch64 aarch64 aarch64 GNU/Linux` |
| Python | `3.8.10` |
| PyTorch | `2.4.1` |
| Ultralytics | `8.3.0` |
| NumPy | `1.24.4` |

核心 AI 计算均在飞腾 CPU 上完成，未使用 CUDA/NPU 作为推理加速路径。

### 2.2 基线模型和基线性能

基线采用 YOLO11n PyTorch FP32，而不是优化后的 ORT/NCNN 数字。这个基线代表“未经部署侧深度优化时，飞腾 CPU 上直接运行主流检测模型”的工程起点，后续每一步提升都围绕它建立证据链。

| Baseline | 作用 | 性能 | 证据 |
|---|---|---|---|
| YOLO11n PyTorch FP32 | 初始工程基线 | 总耗时 `203.47` ms/image，模型推理 `190.67` ms/image，`4.91` FPS | `results/json/model_select_yolo11n_pytorch.json` |
| YOLO11n PyTorch FP32 / COCO full | 公开精度参考 | mAP50 `0.5481`，mAP50-95 `0.3917`，COCO full validation total `296.21` ms/img | `results/raw_csv/val_coco2017_matrix.csv` |
| YOLO11n ORT FP32 | 通用 CPU 部署基线 | mAP50 `0.5471`，mAP50-95 `0.3906`，COCO full inference `61.97` ms/img | `results/json/val_coco_val2017_full_yolo11n_ort_fp32.json` |

## 3. 优化技术路线

整体优化路线如下：

```mermaid
flowchart LR
  A[YOLO11n PyTorch FP32 baseline] --> B[ONNX Runtime CPU baseline]
  B --> C[NCNN FP32 export]
  C --> D[Phytium-aware packing/layout + thread selection]
  D --> E[Native tensor E2E gate]
  E --> F[Size-specific 576 export]
  E --> G[NCNN Winograd-N88 source branch]
  E --> H[Per-level tail + YUV420p direct video chain]
  H --> I[Formal draw+encode output video path]
  E --> J[RegMax/DecodeAware/per-level DFL structure exploration]
```

### 3.1 推理后端迁移：PyTorch -> ORT -> NCNN

PyTorch eager 推理用于初始基线和参考验证，但不是 CPU 部署的最佳形态。ORT 提供通用 CPU 图执行基线，NCNN 更适合 ARM/aarch64 端侧部署。COCO full 结果表明，YOLO11n NCNN FP32 相比 PyTorch/ORT 精度基本保持，同时推理耗时明显降低。

### 3.2 飞腾感知 NCNN packing/layout 和 native E2E gate

NCNN 在 ARM CPU 上有多种 packing/layout 和线程执行路径。我们没有默认使用框架开关，而是在飞腾端对 video tensor 和 COCO real tensor 分别测量，选择最优 packing/layout 配置，并建立 native tensor E2E harness 避免 Python wrapper 干扰。

| 创新 | Baseline | Optimized | Speedup | 证据 |
|---|---:|---:|---:|---|
| Phytium-aware NCNN packing/layout | 49.5885 | 36.4679 | 1.3598 | `results/json/ncnn_runtime_options_yolo11n_video_tensors.json` |
| Packing/layout real-image confirmation | 49.4114 | 36.5598 | 1.3515 | `results/json/ncnn_runtime_options_yolo11n_real_tensors.json` |
| Native tensor E2E harness | 42.9375 | 36.9476 | 1.1621 | `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json` |

### 3.3 Size-specific NCNN 576 export

直接把固定 640 export 的模型用于其他输入尺寸会造成精度或运行异常。因此速度路线采用重新导出的 576 size-specific NCNN 模型，在 full COCO 上验证精度损失，并在飞腾 native E2E 上验证速度收益。

| 路线 | mAP50 | mAP50-95 | Native ms/frame | FPS | 备注 |
|---|---:|---:|---:|---:|---|
| YOLO11n + NCNN FP32 + 640 | 0.546427 | 0.390315 | 36.9476 | 27.0654 | 高精度默认 |
| YOLO11n + NCNN FP32 + 576 size-specific export | 0.531820 | 0.378045 | 28.6809 | 34.8664 | 速度优先 |

### 3.4 NCNN Winograd-N88 源码级热分支

评审最容易质疑“是否只是调框架参数”。Winograd-N88 是回答这个问题的底层证据：我们进入 NCNN Winograd63 热分支，对 tile schedule、pack8 输出路径和内存访问进行定制化探索。当前收益不大，但输出 exact，且通过 relaxed industrial gate。

- Tensor E2E speedup：`1.0163x`。
- Native video total speedup：`1.0155x`。
- 输出一致性：`True`。
- 后续潜力：完整 Winograd conv、activation epilogue fusion、cache-aware tile auto search。

### 3.5 YUV420p direct 视频链路

视频演示不是简单把图片推理循环套到视频上。原始视频读取、BGR/CHW 物化、绘制和编码都会影响最终 FPS。我们将 FFmpeg linked 读帧、YUV420p direct 预处理、per-level tail 解码和正式输出视频路径组合，形成端到端视频链路优化。

| 口径 | Baseline | Candidate | Speedup | 说明 |
|---|---:|---:|---:|---|
| no-output | 32.4651 | 27.2687 | 1.1906 | 性能上界，去除画框/编码 |
| output-video | 36.6881 | 34.6322 | 1.0594 | 正式演示路径，包含画框/编码 |

### 3.6 模型结构与训练参与探索

模型结构分支暂不替代当前最高精度主路线，但它是作品最有原创潜力的方向。RegMax/DecodeAware/per-level DFL 系列围绕 YOLO11n 检测头的 DFL 分布回归展开，目标是让训练中心、ONNX/NCNN 导出图和底层 tail decode 完全一致。当前 per-level tail 已能和视频链路组合，后续若通过 Decode-aware KD、QAT、center search 和 layer-wise centers 恢复精度，可进一步形成自研检测头结构创新。

### 3.7 创新路线的技术层级

为避免把创新点讲成普通工程调参，本文将创新路线分成三层：

| 层级 | 代表工作 | 当前状态 | 技术深度 |
|---|---|---|---|
| 已并入主干 | 飞腾感知 NCNN packing/layout、native tensor E2E gate、size-specific export | 已形成最终 640/576 双路线 | 面向飞腾 CPU 的运行时布局和测量闭环 |
| 端到端系统创新 | YUV420p direct + per-level tail + output-video gate | 已在正式视频输出路径获得 `1.0594x` | 从解码、预处理、tail decode 到画框编码的链路级优化 |
| 深层候选创新 | Winograd-N88、RegMax/DecodeAware/per-level DFL、AOR fast-math fused DFL | 已完成阶段性验证，仍有放大空间 | 进入 NCNN 源码级 kernel、DFL 数学热区和训练-导出-底层一致性 |

## 4. 实验设计与性能对比

实验分三类：

- 精度实验：COCO val2017 full 作为最终 mAP 依据；subset-500/1000 作为迭代门禁。
- 性能实验：飞腾端 native tensor E2E、100 帧视频 E2E、正式 output-video gate。
- 消融实验：INT8、HardSwish、FastSiLU、attention、native full-video 初版等失败路线。

## 5. Speed-Accuracy 权衡

高精度路线和速度优先路线的取舍如下：

| 指标 | 640 高精度 | 576 速度优先 | 差异 |
|---|---:|---:|---:|
| mAP50 | 0.546427 | 0.531820 | -0.0146 |
| mAP50-95 | 0.390315 | 0.378045 | -0.0123 |
| Native ms/frame | 36.9476 | 28.6809 | 1.2882x speedup |

结论：若以精度稳健为首要目标，采用 640 高精度路线；若现场演示或边缘吞吐优先，可采用 576 速度路线，并明确说明精度损失。

## 6. 负结果与工程边界

| 路线 | 结果 | 为什么不进入主线 |
|---|---|---|
| HardSwish Conv-SiLU approximation | subset-500 mAP50 loss 0.082721 | speed exists but accuracy loss is far above gate |
| FastSiLU-LUT512 fused activation | activation p99 abs 0.00003432 | low activation error but no runtime speedup |
| Full NCNN INT8 | mean candidates 0.91 vs fp32 9.21 | slower than FP32 and suppresses detections |
| Protected mixed-INT8 islands | candidate retention 1.0727 | quant/dequant overhead dominates graph-level performance |
| Attention/C2PSA no-training ablation | residual candidate retention 0.9175; local candidate retention 0.0000 | speed lower bound is below 3 percent and local-only collapses candidates |
| Native full-video C++ runner | 100-frame demo output, p95 51.968 ms, frames 100 | complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing |

## 7. 创新点总结

| 层级 | 创新点 | 当前证据 | 价值 |
|---|---|---|---|
| 主创新 | 飞腾感知 NCNN packing/layout + native E2E gate | A/A-real/A2，多口径 `1.16x-1.36x` | 体现硬件适配和测量闭环 |
| 主创新 | YUV420p direct + per-level tail 视频链路 | 正式 output-video `1.0594x` | 体现端到端系统优化 |
| 深度候选 | NCNN Winograd-N88 | exact output，`1.0163x` | 体现底层 kernel 深度 |
| 潜力方向 | RegMax/DecodeAware/per-level DFL | 已接入视频链路 | 有机会形成自研检测头结构创新 |
| 潜力方向 | AOR fast-math fused DFL | 局部数学热区已完成探索 | 可与 TopK/class gate/tail decode 融合，形成面向 YOLO11n DFL 的专用 fast-math kernel |

## 8. 应用前景

本方案适合需要国产 CPU 部署、成本敏感、功耗受限、对实时视频分析有需求的场景，例如边缘安防、工业巡检、园区监控、无人值守检测等。相比依赖专用加速卡，本方案强调在通用飞腾 CPU 上的可复现部署和系统级优化，具备较好的推广价值。

## 9. 复现说明

```bash
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/60_make_final_evidence_package.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/64_audit_final_delivery.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh
PYTHON_BIN=/path/to/project_venv/bin/python python src/analysis/submission_materials_builder.py
```

