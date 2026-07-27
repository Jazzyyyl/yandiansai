# 优化实验总梳理材料

生成时间：2026-06-17 14:06:01

## 0. 使用说明

这份材料用于把近期所有优化探索收束成后续交付报告、PPT、答辩问答的写作底稿。它不替代最终报告，而是回答四个问题：做过什么、为什么这么做、哪些有效、哪些不能宣称为主路线。

使用建议：

- 正文主线优先引用“最终路线”“核心创新点”“关键负结果”。
- 附录放完整实验矩阵、失败路线和证据索引。
- 答辩时强调数据闭环：公开 COCO 精度、飞腾端 E2E 性能、脚本可复现、负结果不隐瞒。

## 1. 当前总结论

- 最终交付审计状态：`pass`，通过 `12/12` 项检查。
- 初始基线：`YOLO11n PyTorch FP32`，总耗时 `203.47` ms/image，模型推理 `190.67` ms/image，约 `4.91` FPS；证据 `results/json/model_select_yolo11n_pytorch.json`。
- 高精度默认路线：`YOLO11n + NCNN FP32 + 640`。
- 速度优先路线：`YOLO11n + NCNN FP32 + 576 size-specific export`。
- 当前最强视频链路优化：`per-level RegMax tail + FFmpeg linked YUV420p direct NEON/OMP`。
- 源码级候选创新：`NCNN Winograd-N88 hot branch`，已通过 relaxed industrial gate。
- INT8、HardSwish、FastSiLU-LUT、attention 无训练消融等保留为负结果或消融证据，不进入最终主路线。

## 2. 最终路线矩阵

| Profile | Route | Role | mAP50 | mAP50-95 | Native ms/frame | Native FPS | Evidence |
|---|---|---|---:|---:|---:|---:|---|
| accuracy_profile | YOLO11n + NCNN FP32 + 640 | maximum-accuracy default | 0.546427 | 0.390315 | 36.9476 | 27.0654 | `results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json` |
| speed_profile | YOLO11n + NCNN FP32 + 576 size-specific export | speed-priority candidate | 0.531820 | 0.378045 | 28.6809 | 34.8664 | `results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json` |

写作口径：640 路线承担最终精度稳定性，576 路线承担速度优先交付；二者都必须和 COCO full 结果绑定，避免只用 demo 视频证明精度。

## 2.1 Baseline 定义

正式交付材料中只采用 YOLO11n 作为模型主线。baseline 分成三类口径，避免把单图 smoke、COCO full 和视频 E2E 混成一个数字：

| Baseline | 用途 | 关键数字 | 证据 |
|---|---|---|---|
| YOLO11n PyTorch FP32 | 初始工程基线 | 总耗时 `203.47` ms/image，模型推理 `190.67` ms/image，约 `4.91` FPS | `results/json/model_select_yolo11n_pytorch.json` |
| YOLO11n PyTorch FP32 / COCO full | 公开精度参考基线 | mAP50 `0.5481`，mAP50-95 `0.3917`，COCO full validation total `296.21` ms/img | `results/raw_csv/val_coco2017_matrix.csv` |
| YOLO11n ORT FP32 | 通用 CPU 部署基线 | mAP50 `0.5471`，mAP50-95 `0.3906`，COCO full inference `61.97` ms/img | `results/json/val_coco_val2017_full_yolo11n_ort_fp32.json` |

## 3. 公开标准数据集精度闭环

赛题未限定私有业务场景，因此最终精度依据采用 COCO val2017 full。subset-500/subset-1000 用于迭代筛选，COCO8 和 demo 视频只做 smoke test。

| Model/Route | Engine | mAP50 | mAP50-95 | Precision | Recall | Inf ms/img | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| /home/thtf/phytium_vision_turbo/models/raw/yolo11n.pt | pytorch_ultralytics | 0.5481436397116815 | 0.39174198577055164 | model_defined |  |  |  |
| /home/thtf/phytium_vision_turbo/models/onnx/yolo11n_640.onnx | onnxruntime_cpu | 0.5471387406820905 | 0.390590928616613 | model_defined |  |  |  |
| /home/thtf/phytium_vision_turbo/models/ncnn/yolo11n_ultralytics_ncnn_model | ncnn | 0.5464274369281921 | 0.39031526150323054 | model_defined |  |  |  |

核心结论：YOLO11n NCNN FP32 相比 YOLO11n PyTorch/ORT FP32 的 full COCO 精度基本保持，同时将部署侧推理时间从 PyTorch/ORT 的高耗时基线推进到可交付的 NCNN FP32 路线。

## 4. 核心创新点与可写入正文的成果

| ID | Name | Mechanism | Metric | Baseline | Optimized | Speedup | Decision | Evidence |
|---|---|---|---|---:|---:|---:|---|---|
| A | Phytium-aware NCNN packing/layout | Enable NCNN packing layout and choose measured thread/runtime settings on Phytium D3000. | video tensor model segment | 49.5885 | 36.4679 | 1.3598 | promote_primary | `results/json/ncnn_runtime_options_yolo11n_video_tensors.json` |
| A-real | Packing/layout real-image confirmation | Repeat packing/layout measurement on dumped COCO image tensors. | real COCO tensor model segment | 49.4114 | 36.5598 | 1.3515 | support_primary | `results/json/ncnn_runtime_options_yolo11n_real_tensors.json` |
| A2 | Native tensor E2E harness | Remove Python wrapper overhead for model-output decode and NMS timing. | 100 video tensors x 3 runs | 42.9375 | 36.9476 | 1.1621 | promote_measurement_harness | `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json` |
| G | Size-specific NCNN 576 export | Re-export the NCNN model for 576 input instead of resizing a fixed 640 export. | full COCO + native tensor E2E |  |  | 1.2882 | promote_speed_profile | `results/json/final_route_profiles.json` |
| H | NCNN Winograd-N88 source-level hot branch | Tune NCNN Winograd63 blocked input-pack, pack8 output fast path, and TILE_N=88 schedule for the Phytium hot branch. | tensor replay + native video transfer | 36.2638 | 35.6807 | 1.0163 | mainline_source_candidate_relaxed_gate | `results/json/winograd_n88_delivery_candidate.json` |
| I | Per-level tail + YUV420p direct video chain | Stack the direction-3 per-level RegMax fast tail decoder with a FFmpeg-linked YUV420p direct NEON/OMP preprocessing path, removing pipe decode overhead and BGR/CHW materialization from the no-draw native video timing loop. | 100-frame no-draw native video E2E | 32.4651 | 27.2687 | 1.1906 | promote_combo_candidate | `results/json/perlevel_yuv_direct_video_gate_100f.json` |
| I-output | Per-level tail + YUV420p direct output-video path | Use the same YUV direct tensor path, then materialize a BGR frame from the decoded AVFrame only when drawing/encoding is requested. This keeps the demo path faithful while accounting for output cost. | 100-frame draw+encode native video E2E | 36.6881 | 34.6322 | 1.0594 | promote_combo_candidate | `results/json/perlevel_yuv_direct_video_output_100f.json` |

建议正文写法：

- `A/A-real` 写成飞腾 CPU 上 NCNN packing/layout 的体系化选择，而不是简单打开开关。
- `A2` 写成度量闭环创新：没有这个 native tensor E2E，后续底层优化很容易被 Python wrapper 噪声误导。
- `G` 写成 size-specific export 策略：重新导出模型，而不是把固定 640 模型直接 resize。
- `H` 写成源码级热分支候选：收益不大但技术深，且输出完全一致，适合答辩展示深度探索。
- `I/I-output` 写成视频链路组合优化：从 benchmark-only 推进到可画框、可编码的正式演示路径。

## 4.1 需要突出的主创新与潜力方向

| 层级 | 创新方向 | 当前证据 | 为什么有潜力 | 交付写法 |
|---|---|---|---|---|
| 主创新 1 | 飞腾感知的 NCNN packing/layout + native E2E 测量闭环 | `A/A-real/A2`，最高 `1.3598x`，native E2E `1.1621x` | 直接作用在模型主耗时段，且有真实 COCO tensor 与视频 tensor 双证据 | 硬件适配和测量体系创新 |
| 主创新 2 | YUV420p direct 视频链路 + per-level tail 组合 | `I` no-output `1.1906x`，`I-output` 正式输出 `1.0594x` | 不是单算子 microbench，而是读帧、预处理、解码尾部、输出视频的组合优化 | 端到端流水线创新 |
| 深度候选 1 | NCNN Winograd-N88 源码级热分支 | `H` tensor `1.0163x`，输出 exact | 收益小但技术深，说明我们进入 NCNN kernel、tile、pack8 和缓存路径 | 源码级算子创新候选 |
| 深度候选 2 | RegMax/DecodeAware/per-level DFL 训练-导出-解码协同 | per-level tail 已能接入视频链路 | 如果后续精度恢复成功，可形成我们自己的模型结构-底层解码联合方案 | 高创新潜力分支 |
| 保留方向 | AOR/fast-math 与 DFL/top-k 融合 | microbench 有局部价值，默认 E2E 占比不足 | 未来若把 class gate、DFL decode、TopK 下沉为 fused tail kernel，有机会放大收益 | 潜力方向，不写成当前主成果 |

## 5. 负结果与取舍边界

| ID | Candidate | Best variant | Speedup | Accuracy/smoke signal | Failure reason | Decision | Evidence |
|---|---|---|---:|---|---|---|---|
| B2 | HardSwish Conv-SiLU approximation | all | 1.0928 | subset-500 mAP50 loss 0.082721 | speed exists but accuracy loss is far above gate | reject_after_accuracy_gate | `results/json/hardswish_approx_summary.json` |
| B3 | FastSiLU-LUT512 fused activation | all | 1.0001 | activation p99 abs 0.00003432 | low activation error but no runtime speedup | reject_before_accuracy_gate | `results/json/fastsilu_lut_summary.json` |
| F | Full NCNN INT8 | calib500 | 0.8750 | mean candidates 0.91 vs fp32 9.21 | slower than FP32 and suppresses detections | reject_before_full_coco | `results/json/ncnn_int8_calib500_native_e2e_100f.json` |
| F3 | Protected mixed-INT8 islands | conv9 | 0.9492 | candidate retention 1.0727 | quant/dequant overhead dominates graph-level performance | reject_mixed_int8_before_accuracy | `results/json/ncnn_mixed_int8_summary.json` |
| C | Attention/C2PSA no-training ablation | residual_only | 1.0122 | residual candidate retention 0.9175; local candidate retention 0.0000 | speed lower bound is below 3 percent and local-only collapses candidates | reject_attention_ablation_before_accuracy | `results/json/attention_ablation_summary.json` |
| A3 | Native full-video C++ runner | threads=8, packing=True | 0.9029 | 100-frame demo output, p95 51.968 ms, frames 100 | complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing | keep_demo_harness_not_promote | `results/json/native_video_e2e_yolo11n_100f.json` |

这些负结果很重要：它们证明我们不是只挑好看的数字，而是按统一 gate 进行取舍。交付报告中建议用一张“失败路线表”说明 INT8、activation approximation、attention ablation 为什么没有进入最终路线。

## 6. 按阶段梳理我们的实验路线

### 6.1 阶段 P0-P2：环境、模型与公开数据集

- 在飞腾 Kylin/aarch64 环境搭建 Python、Ultralytics、ONNX Runtime、NCNN、FFmpeg dev 等运行环境。
- 以 YOLO11n PyTorch FP32 作为初始 baseline，记录 200ms 级单图推理基线，再建立 ORT、NCNN 的统一对比。
- 确认赛题可使用公开标准数据集后，固定 COCO val2017 full 作为最终精度主证据。
- 产物：`scripts/23_prepare_coco.sh`、`scripts/24_validate_public_matrix.sh`、`scripts/25_accuracy_gate.sh`、`docs/report/public_dataset_accuracy.md`。

### 6.2 阶段 P3-P5：后端迁移与主路线选择

- PyTorch 作为训练/参考基线，ORT FP32 作为通用 CPU baseline，NCNN FP32 作为飞腾 ARM 部署后端。
- COCO full 证明 YOLO11n NCNN FP32 精度损失极小，速度显著优于 ORT。
- ORT INT8 QDQ 和 NCNN INT8/mixed INT8 均未通过速度+精度双门禁，因此不进入主线。

### 6.3 阶段 P6-P8：视频流水线与 native 测量闭环

- 建立 100 帧视频 E2E benchmark，记录 read/preprocess/inference/decode/NMS/draw/encode。
- 建立 native tensor E2E，剥离 Python wrapper，作为底层算子优化的统一门禁。
- 通过 operator time priority 明确高耗时区域：conv、layout、video read/preprocess、swish，而不是盲目优化小占比 NMS。

### 6.4 方向一：NCNN 源码级算子优化

- 深入分析 convolution kernels、Winograd63、1x1、3x3s2、packing、tile schedule。
- 尝试 exact-shape kernel、Winograd input/output path、N88 tile、576 tile-only transfer。
- 正结果：N88 在 640 热分支上通过 relaxed gate，tensor speedup `1.0163x`，video total `1.0155x`，输出完全一致。
- 负结论：576 tile-only sweep 最好正式结果约 `1.0055x`，不足以进入主线；单独优化 Winograd transform/pack 容易被调度、cache、allocator 和分支成本抵消。

### 6.5 方向二：端到端预处理与视频链路优化

- 配置 FFmpeg dev、Ne10、AOR 等库，分析哪些库适合视频 decode/scale/color/resize。
- 重点推进 FFmpeg linked + YUV420p direct NEON/OMP，避免 pipe/BGR/CHW 物化。
- 正结果：per-level tail + YUV direct no-output gate 从 `32.4651` 到 `27.2687` ms/frame，`1.1906x`。
- 进一步主干化：output-video gate 支持画框和编码，从 `36.6881` 到 `34.6322` ms/frame，`1.0594x`，可用于答辩演示。

### 6.6 方向三：模型结构与训练参与优化

- 从 naive RegMax4/8 到 RP-DFL、DRP-DFL、DecodeAware9、RegMax10 KD、per-level RegMax12、center-aware recovery，逐步探索训练-导出-底层解码一致性。
- 关键经验：只压缩 DFL bins 会严重损伤定位；必须保持距离范围、中心定义和导出/解码一致。
- DecodeAware9/RegMax12 证明结构改造可部署，但严格 COCO 精度仍低于 YOLO11n FP32 主线。
- per-level RegMax12 + perlevel_tail_fast 成为最强结构创新证据，并已和 YUV direct 视频链路组合。

### 6.7 方向四：量化、激活近似与 fast-math

- ORT INT8 QDQ、NCNN full INT8、protected mixed INT8 均未通过速度+精度双门禁。
- HardSwish 有速度收益但 COCO 损失过大；FastSiLU-LUT 误差低但 E2E 无收益。
- AOR fast-math 在 DFL microbench 上有效，但 DFL decode 总占比太小，默认场景 E2E 收益不足；适合保留为 DFL+TopK 融合方向。

## 7. 核心创新对比矩阵

| Route | Status | Mechanism | mAP50 | mAP50-95 | Video FPS | Decision |
|---|---|---|---:|---:|---:|---|
| Baseline-ORT | measured | ONNX Runtime CPU baseline | 0.5471 | 0.3906 | 14.61 | reference baseline |
| Baseline-NCNN | measured | Ultralytics NCNN FP32 baseline | 0.5464 | 0.3903 | 23.07 | current fastest delivered route |
| A-packing-layout | measured | Phytium-aware NCNN packing/layout selection | 0.5464 | 0.3903 | 0.00 | keep as primary innovation |
| B-conv-swish | screened | Conv+Swish repeated-chain fusion or approximation | 0.0000 | 0.0000 | 0.00 | no lossless param fusion; needs custom kernel or gated HardSwish approximation |
| C-attention-ablation | screened | Attention/C2PSA bypass or lightweight replacement | 0.0000 | 0.0000 | 0.00 | high novelty, high accuracy risk; subset-500 gate required |
| D-candidate-pruning | measured | Detection-head candidate budget before NMS | 0.0000 | 0.0000 | 0.00 | ablation until COCO gate passes |
| E-input-size | measured | Input-size ladder and dynamic resolution policy | 0.0003 | 0.0001 | 0.67 | reject for current NCNN export |
| H-winograd-n88 | measured | NCNN source-level Winograd hot-branch schedule and memory-path tuning | 0.5464 | 0.3903 | 20.94 | promote under relaxed industrial gate |
| I-perlevel-yuv-direct | measured | Stack per-level RegMax tail decoder with FFmpeg-linked YUV420p direct NEON/OMP preprocessing | 0.5464 | 0.3903 | 36.67 | promote video-chain combo candidate |
| I-output-video | measured | Formal draw+encode demo path using YUV direct tensor input plus on-demand BGR frame materialization | 0.5464 | 0.3903 | 28.87 | promote formal output-video path |

## 8. 交付报告写作建议

建议最终交付材料按以下结构组织：

1. 赛题理解与硬件环境：强调飞腾 CPU、aarch64、Linux 用户态 AI 推理吞吐优化。
2. 数据集与评价口径：COCO val2017 full 是精度主证据，视频只做 E2E 性能和演示。
3. Baseline：YOLO11n PyTorch FP32、YOLO11n ORT FP32、YOLO11n NCNN FP32、INT8 初筛。
4. 优化总路线：从后端迁移、布局选择、native 测量，到模型结构和源码级 kernel。
5. 核心创新点：A/A2/G/H/I/I-output，每个创新点给机制、数字、证据路径。
6. 负结果：INT8、HardSwish、FastSiLU、attention、native full-video 初版、576 tile-only。
7. 最终路线与可复现：脚本、JSON、CSV、报告、视频、审计结果。

建议图表：

- 最终路线延迟柱状图：`results/figures/final_evidence/final_route_latency.png`。
- 创新点加速图：`results/figures/final_evidence/innovation_speedup.png`。
- 负结果速度图：`results/figures/final_evidence/rejected_candidate_speedup.png`。
- 视频链路阶段耗时表：来自 `perlevel_yuv_direct_video_output_100f.md`。
- COCO full 精度表：来自 `public_dataset_accuracy.md` 和 `val_coco2017_matrix.csv`。

## 9. 不应过度宣称的内容

- 不宣称 INT8 是最终加速路线；当前 INT8 在飞腾端没有赢过 packed FP32。
- 不把 demo 视频当作 mAP 精度证据；mAP 只引用 COCO val2017。
- 不宣称 Winograd-N88 已带来大幅加速；它是源码级深度候选，收益是 relaxed gate 级别。
- 不宣称所有 YUV direct 场景都更快；目前证据限定在当前 demo 视频、per-level tail、100 帧 gate。
- 不宣称 AOR 能全面替代数学算子；它主要适合 DFL/softmax 微热区，默认 E2E 占比不足。

## 10. 复现命令入口

```bash
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/60_make_final_evidence_package.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/64_audit_final_delivery.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/212_run_perlevel_yuv_direct_video_gate.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/213_run_perlevel_yuv_direct_video_output_gate.sh
PYTHON_BIN=/path/to/project_venv/bin/python bash scripts/49_make_final_delivery.sh
```

## 11. 证据索引

| Section | Artifact | Status | Role | How to use |
|---|---|---|---|---|
| final | `docs/report/final_evidence_package.md` | present | 最终证据包正文 | 报告正文中的最终路线、创新点、负结果可直接引用 |
| final | `results/json/final_evidence_package.json` | present | 最终证据包结构化数据 | 作为所有最终数字的机器可追溯来源 |
| final | `docs/report/final_route_profiles.md` | present | 最终路线画像 | 用于解释 640 高精度路线、576 速度路线和视频链路候选 |
| final | `docs/report/core_innovation_comparison.md` | present | 核心创新对比矩阵 | 用于写创新点对比表和取舍逻辑 |
| final | `docs/report/delivery_writing_blueprint.md` | present | 交付写作蓝图 | 用于把证据转换为报告、PPT 和答辩 claim register |
| final | `results/raw_csv/delivery_claim_register.csv` | present | 交付 claim register | 用于检查每条可写结论的证据和限定语 |
| final | `docs/report/final_delivery_audit.md` | present | 最终交付审计 | 用于证明关键材料、视频、图表和证据包齐全 |
| accuracy | `docs/report/public_dataset_accuracy.md` | present | 公开数据集精度报告 | 用于写 COCO val2017 数据集口径和精度门禁 |
| accuracy | `results/raw_csv/val_coco2017_matrix.csv` | present | COCO 精度矩阵 CSV | 用于生成主精度表 |
| baseline | `docs/report/model_selection.md` | present | 模型选择报告 | 用于解释 YOLO11n PyTorch baseline、ORT、NCNN、INT8 的选择 |
| video | `docs/report/video_benchmark_real.md` | present | 早期视频 E2E benchmark | 用于写 ORT/INT8/NCNN 初始视频对比 |
| video | `docs/report/perlevel_yuv_direct_video_gate_100f.md` | present | YUV direct no-output gate | 用于写最高视频链路收益 |
| video | `docs/report/perlevel_yuv_direct_video_output_100f.md` | present | YUV direct output-video gate | 用于写可演示正式输出路径 |
| video | `videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4` | present | candidate 输出视频 | 用于答辩演示 |
| direction1 | `docs/report/winograd_n88_delivery_candidate.md` | present | Winograd-N88 交付候选 | 用于写源码级 NCNN 热分支创新 |
| direction1 | `docs/report/winograd_img576_tile_sweep_summary.md` | present | 576 tile-only sweep | 用于写为什么停止 tile-only 迁移 |
| direction1 | `docs/report/winograd_e2e_gap_analysis.md` | present | Winograd E2E gap 分析 | 用于解释 microbench 与真实 E2E 差异 |
| direction1 | `docs/report/convolution_kernel_optimization_audit.md` | present | 卷积核优化审计 | 用于写卷积方向探索边界 |
| direction1 | `docs/report/convolution_kernel_route_map.md` | present | 卷积核路线图 | 用于写方向一后续可能性 |
| direction2 | `docs/report/first_layer_fusion_feasibility.md` | present | 首层/YUV/预处理融合可行性 | 用于写视频链路优化推理 |
| direction2 | `docs/report/operator_time_priority.md` | present | 耗时优先级图 | 用于说明为什么先优化高占比链路 |
| direction3 | `docs/report/d3_direction3_structure_innovation.md` | present | 方向三结构创新总述 | 用于写 RegMax/RP-DFL/DRP/DecodeAware 的研究脉络 |
| direction3 | `docs/report/d3_perlevel_precision_recovery_final.md` | present | per-level 精度恢复 | 用于写方向三最终结构候选 |
| direction3 | `docs/report/d3_perlevel_r6_centeraware_recovery.md` | present | R6 center-aware recovery | 用于写训练-导出-底层解码一致性 |
| quant | `results/json/ncnn_int8_calib500_native_e2e_100f.json` | present | NCNN INT8 E2E | 用于写 INT8 负结果 |
| quant | `results/json/ncnn_mixed_int8_summary.json` | present | mixed INT8 汇总 | 用于写 protected mixed-INT8 负结果 |
| activation | `docs/report/hardswish_approx_operator.md` | present | HardSwish 近似 | 用于写速度有收益但精度失败 |
| activation | `docs/report/fastsilu_lut_operator.md` | present | FastSiLU LUT | 用于写误差低但无 E2E 收益 |
| aor | `docs/report/aor_fast_math_stage3_summary.md` | present | AOR fast-math 阶段总结 | 用于写 AOR 只适合 DFL 热区的结论 |
| aor | `docs/report/aorlib_tail_conf0p001_fullgate_gate.md` | present | AOR libmath tail gate | 用于写官方 AOR 接入门禁 |
| attention | `results/json/attention_ablation_summary.json` | present | Attention/C2PSA 消融 | 用于写结构消融负结果 |
| figures | `results/figures/final_evidence/final_route_latency.png` | present | 最终路线延迟图 | 用于报告/PPT 图表 |
| figures | `results/figures/final_evidence/innovation_speedup.png` | present | 创新点加速图 | 用于报告/PPT 图表 |
| figures | `results/figures/final_evidence/rejected_candidate_speedup.png` | present | 负结果速度图 | 用于说明取舍 |
| archive | `docs/report/experiment_archive_index.md` | present | 交付实验档案索引 | 用于追溯正式交付叙事相关报告、JSON、CSV |
| archive | `results/json/experiment_archive_index.json` | present | 交付实验档案摘要 | 用于检查档案数量和分类覆盖 |
| archive | `results/raw_csv/experiment_archive_index.csv` | present | 交付实验档案 CSV | 用于按分类筛选正式实验文件 |
| archive | `results/raw_csv/experiment_timeline_index.csv` | present | 阶段实验日志 CSV | 用于按时间线写实验过程 |

## 12. 后续写交付材料的最小闭环

如果下一步直接开始撰写最终报告，最小证据闭环建议使用：

- `public_dataset_accuracy.md`：证明公开标准精度。
- `delivery_writing_blueprint.md`：把结论转换成报告/PPT/答辩 claim register。
- `final_route_profiles.md`：证明最终路线和速度/精度取舍。
- `core_innovation_comparison.md`：证明创新点不是单点 benchmark。
- `perlevel_yuv_direct_video_output_100f.md`：证明视频链路优化可演示。
- `winograd_n88_delivery_candidate.md`：证明源码级深度探索。
- `final_delivery_audit.md`：证明交付证据齐全。

## 13. 交付实验档案索引

- 交付档案索引：`docs/report/experiment_archive_index.md`。
- 交付档案 CSV：`results/raw_csv/experiment_archive_index.csv`。
- 时间线 CSV：`results/raw_csv/experiment_timeline_index.csv`。
- 当前索引覆盖实验工件：`2623` 个；阶段日志：`30` 条。

这部分用于交付材料撰写时的追问追溯：如果正文中提到某条路线“尝试过但未进入主线”，可以到交付档案索引按分类找到对应报告、JSON 和 CSV。正文不建议直接塞入全部工件清单，附录或答辩备查即可。

