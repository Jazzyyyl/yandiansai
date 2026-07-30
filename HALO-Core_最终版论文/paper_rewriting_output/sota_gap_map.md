# HALO-Core：SOTA 与真实差距映射

## 1. 范围、证据与归因口径

本映射聚焦 **飞腾 D3000（AArch64）CPU 上 YOLO11n 的高效推理**。外部材料只用于判断已有技术和研究空白；HALO-Core 的性能、精度与归因只采用本地冻结证据。证据优先级遵循 `source_map.md`：`REF024`（HC-CV44 冻结声明）→ `REF025`（统一完整视频）→ `REF026`（96 张量与单变量消融）→ `REF027`（最终二进制 COCO val2017 全量复验）→ `REF010`/`REF008`（历史机制与归因规范）。其中，`REF025`、`REF026` 人类可读报告保留的 `0.377211065` 已被 `REF024`、`REF027` 的直接复验值 **0.377431361** 取代；`REF010` 的 PMU 表也因模型身份早于 HC-CV44，只能作次级机制证据。

归因标签固定为：`F`=框架迁移，`P`=公共参数配置，`G`=图/模型/量化，`K`=自研内核与数据流，`U`=NCNN 上游能力。只有在同图、同权重、同输入、同运行时基础上仅切换一个 HALO 补丁或开关的成对 A/B，才计为 `K`。

### 近年高质量一手 SOTA 锚点

以下例子用于界定“已有工作已经做到什么”，并非与 HC-CV44 的跨硬件数值排名：

1. [MobileDets（CVPR 2021）](https://openaccess.thecvf.com/content/CVPR2021/html/Xiong_MobileDets_Searching_for_Object_Detection_Architectures_for_Mobile_Accelerators_CVPR_2021_paper.html)：把实测移动硬件延迟纳入检测器架构搜索，说明硬件感知的精度—延迟协同设计已是既有路线。
2. [YOLObile（AAAI 2021）](https://ojs.aaai.org/index.php/AAAI/article/view/16179)：联合结构化稀疏、编译优化与移动端执行，说明“压缩—编译协同”本身不是新的总概念。
3. [HAWQ-V3（ICML 2021）](https://proceedings.mlr.press/v139/yao21a.html)：硬件感知混合精度、整数化执行与部署闭环已经得到系统研究。
4. [MLPerf Mobile（MLSys 2022）](https://proceedings.mlsys.org/paper_files/paper/2022/hash/a2b2702ea7e682c5ea2c20e8f71efb0c-Abstract.html)：以固定模型、数据集、质量目标和运行规则比较移动软件栈，强调透明口径与可复现性。
5. [ROLLER（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/zhu)：用与硬件特征对齐的 tile/shape 构造专用张量程序，说明 shape specialization 已是成熟编译方向。
6. [TensorIR（ASPLOS 2023）](https://doi.org/10.1145/3575693.3576933)：把硬件张量原语和自动程序优化纳入统一抽象，覆盖循环、tile 与后端特化。
7. [Welder（OSDI 2023）](https://www.usenix.org/conference/osdi23/presentation/shi)：联合优化算子内/算子间数据复用与融合，说明融合和中间张量流量优化已有强基线。
8. [YOLOBench（ICCVW 2023）](https://openaccess.thecvf.com/content/ICCV2023W/RCV/html/Lazarevich_YOLOBench_Benchmarking_Efficient_Object_Detectors_on_Embedded_Systems_ICCVW_2023_paper.html)：在 ARM CPU 等嵌入式平台上对大量 YOLO 变体做受控精度—延迟比较，表明“ARM 上最快”必须有同协议广泛基线支撑。
9. [YOLOv10（NeurIPS 2024）](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c34ddd05eb089991f06f3c5dc36836e0-Abstract-Conference.html)：从模型设计与 NMS-free 后处理联合推进端到端效率，说明检测头/尾部重构并非空白领域。

官方技术边界还包括：[YOLO11 官方说明](https://docs.ultralytics.com/models/yolo11/)、[NCNN 官方仓库](https://github.com/Tencent/ncnn)、[NCNN 运行选项](https://github.com/Tencent/ncnn/blob/master/src/option.h)、[NCNN 图优化](https://github.com/Tencent/ncnn/wiki/use-ncnnoptimize-to-optimize-model)、[ONNX Runtime 图优化](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)、[ONNX Runtime 量化](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)、[Arm Compute Library](https://github.com/ARM-software/ComputeLibrary)、[XNNPACK](https://github.com/google/XNNPACK)、[oneDNN 的 AArch64/ACL 集成](https://uxlfoundation.github.io/oneDNN/dev_guide_build_options.html#onednn-aarch64-use-acl)、[Winograd CNN 卷积原论文](https://openaccess.thecvf.com/content_cvpr_2016/html/Lavin_Fast_Algorithms_for_CVPR_2016_paper.html)与[XNNPACK 的 Indirect Convolution 原论文](https://arxiv.org/abs/1907.02129)。

## 2. SOTA—证据—真实差距表

| Candidate Contribution | What SOTA Already Does | User Evidence | Real Gap | Claim Strength | Risk |
|---|---|---|---|---|---|
| **F｜PyTorch→ORT→NCNN→HC-CV44 的后端迁移与四路线基线** | YOLO11 官方已给出导出/部署能力；ORT 默认执行图简化、融合与布局优化；NCNN 本身就是面向移动/嵌入式 ARM 的高性能运行时。因此换后端及其内存、线程和算子库收益是既有工程路径，不是 HALO 自研算法。 | `REF025` 同一完整视频输入的后端前向：PyTorch `182.135`、ORT `65.154`、初赛 NCNN `40.614`、HC-CV44 `26.660 ms`；`REF027` 给出同一 COCO val2017 5,000 图四路线精度。正式表排除 stock NCNN。 | 真正价值是 **在 D3000 上把跨框架背景、模型变化和自研内核分账，并以统一输入重新测量**；不是发明新的后端迁移方法。 | **基线/背景，不计贡献。** 可作为系统收益外层参照。 | 把 `6.8319×`（PyTorch→HC-CV44）或 `2.4439×`（ORT→HC-CV44）写成自研加速；忽略图、精度和执行边界变化。 |
| **P/U｜线程、packing、FP16/INT8、Winograd/SGEMM 与 NCNN 上游能力** | NCNN `Option` 已原生提供 `num_threads`、packing、Winograd、SGEMM、INT8 和 FP16 开关；ACL 同时提供 GEMM、Winograd、FFT、Direct/Indirect-GEMM 与多精度内核。Winograd 降低小卷积算术量是 2016 年已确立方法。 | `REF026`：1→8 线程为 `2.975×`、8 线程并行效率 `37.2%`；packing=0 和关闭全部 FP16 均无法 extract。`source_map.md` 明确这些属于 `P/U`。 | 可报告 **D3000 参数敏感性、无效配置和最终可运行契约**；不存在新的 Winograd、packing 或线程算法证据。 | **弱；工程配置/负结果。** | 把公共开关称为自研内核；把无法运行的 packing=0/“严格 FP32”当作有效基线；宣称发明或改进了 Winograd。 |
| **G｜three-island mixed-QAT INT8 与精度预算闭环** | HAWQ-V3、HAQ 等已研究硬件感知混合精度；ORT 支持 QDQ/QOperator、静态量化和 QAT 模型执行；NCNN 官方也支持 PTQ INT8 与混合精度。因此 QAT/INT8/mixed precision 本身不是新贡献。 | `REF027`：HC-CV44 最终二进制直接复验 `mAP50-95=0.377431361`、`mAP50=0.535096395`、`mAP75=0.410365727`；相对 FP32 parent 为 `-0.002407244`，在预设 `0.003` 预算内；R2 为真实推理，R3 是零推理 post-hoc 单侧门修复。 | 可发表的是 **特定 YOLO11n—NCNN—D3000 部署图的混合精度选择、输出契约和全量 COCO 审计闭环**。若要把量化方法本身作为算法贡献，仍缺层级位宽搜索方法及同运行时量化单变量消融。 | **中：系统集成证据；量化算法创新为弱/无。** | 写成“无精度损失”或“与原始 PyTorch 完全同精度”；把四路线 mAP 差全部归因量化；隐藏 R2/R3 门禁修复。 |
| **G｜图融合、异构检测头与图外 D4 解码/NMS 的图—运行时协同** | NCNN `ncnnoptimize` 已融合 Conv-BN、Conv-ReLU 等；ORT 已有 Conv/Add/BN/Activation 等融合；YOLObile、MCUNet、Welder 和 YOLOv10 均已展示模型/编译/尾部联合优化。一般“算子融合”或“端到端协同”不是新概念。 | `REF026`：原始前三路线输出 `84×8400` 解码预测，HC-CV44 输出三尺度 HALO 原始头并在图外 D4 解码；等语义 NCNN 核心由 `36.269` 到 `26.252 ms`，节省 `10.018 ms`（`27.62%`），但这是复合升级；`preliminary runtime + final model` 最终输出不兼容，故无纯模型消融。 | 真实 gap 是 **面向固定 HALO 图热点与 D3000 的图—运行时输出协议，以及前向+路线正确解码+class-aware NMS 的等语义比较**。目前仍缺可用的“仅换图/模型、运行时不变”A/B，故不能拆出纯 `G` 数字。 | **中：系统协同主张；纯图/纯融合定量主张不足。** | 把 `27.62%` 全称为卷积、融合或模型收益；把跨图原始前向直接相减；声称 NMS-free（HC-CV44 仍执行 class-aware NMS）。 |
| **K｜Conv1 固定首层 shape 的 no-pad + Ho16 直接内核** | ACL 已有多卷积算法与微架构优化；Ansor/TensorIR 可按硬件自动生成/特化张量程序；NCNN 官方也公开 NEON 内核优化路径。因此“写 NEON/直接卷积”不够构成新颖性。 | `REF026`：固定最终图、权重、96 张量、线程、packing 与输出，仅切换 Conv1；中位节省 `1.08075 ms`、降幅 `3.42%`、`6/6` 配对获胜，注册输出逐字节一致。`REF010` 给出目标 shape `640²×3→320²×16` 与 D3000 ASIMD/FP16 约束。 | 可发表 gap 是 **在 NCNN 执行底座中，对该 YOLO11n 首层固定 shape 设计 no-pad、Ho16 数据流，并以单开关严格 A/B 证明 D3000 条件效应**。 | **强（局部 `K`）。** 适合作为核心贡献之一。 | 声称通用于所有卷积/YOLO/ARM；只写“NEON 优化”而不说明 shape、数据流和对照；宣称依赖未实测的 SVE/I8MM。 |
| **K｜Conv7 稀疏 padding + outlined AArch64 热路径** | Indirect Convolution 已通过指针间接层避免 im2col 重排并支持任意 padding；现代运行库也普遍选择专用 padding/边界路径。因此“避免无用 padding 数据移动”不是全新思想。这里的“稀疏 padding”也不同于 YOLObile/PatDNN/XNNPACK 论文中的**权重稀疏**。 | `REF026`：Conv7 单变量中位节省 `0.5557 ms`、降幅 `1.82%`、`6/6` 获胜，固定图/权重/输入且输出一致；`REF010`：只生成卷积实际读取的边界，并将热循环 outline 为 AArch64 thunk。 | 真实 gap 是 **针对该层实际边界访问模式的最小 padding 生成 + 热代码体积/取指友好的 outlined 实现，并在 D3000 上闭环验证**；贡献必须限定到命中的 shape/父版本。 | **中—强（局部 `K`）。** | 称为新的稀疏卷积或普适 padding 算法；把节省外推到所有层；没有代码/访问量分析时过度解释为缓存 miss 降低。 |
| **K｜Conv2 shape-first + outlined-H10 热路径** | ROLLER 以硬件对齐 tile shape 构造内核；Ansor/TensorIR 已系统化 shape/硬件特化。因此 shape specialization、条件外提和 loop outlining 本身均有充分先例。 | `REF026`：Conv2 单变量中位节省 `0.8563 ms`、降幅 `2.86%`、`6/6` 获胜且输出一致；`REF024`：相邻 HC40→HC44 在完整视频推理段节省 `0.705737 ms`，三个场景均 `3/3` 获胜。 | 真实 gap 是 **完整目标 shape 先判定、内层 flag 读取外提、H10 热路径 outline，并同时通过冻结张量 A/B 与完整视频晋级门**。这比一般“shape 特化”更具体、可证伪。 | **强（局部 `K`），且端到端证据最完整。** | 将张量中位节省 `0.8563 ms` 与视频节省 `0.705737 ms` 混作同一统计量或重复计入；外推到其他输入尺寸/CPU。 |
| **K+G｜HALO-Core 图—内核协同系统及非可加贡献账本** | MNN、MCUNet、YOLObile 等已证明模型—编译器—运行时协同的价值；Welder 进一步表明算子内与算子间数据流存在交互。仅“联合优化”不构成独创。 | `REF026` 三个单变量 A/B 均为 6 对重启并保持注册输出；三项围绕不同父版本，明确不可相加。等语义初赛 NCNN→HC-CV44 为 `1.382×`，仅可称复合端点。`REF024` 还保留 HC52 等未过视频门路线。 | 真实系统贡献在于 **把固定部署图、三项 D3000 定向内核、精度审计、失败保留和 F/P/G/K/U 分账组织成可复现实验链**。这是一项证据化系统工程贡献，而非新的通用编译器。 | **中—强（系统论文定位）。** | 把 `1.08075+0.5557+0.8563 ms` 当累计净收益；把初赛→最终的 `27.62%` 全归自研 K；删除 DROP/FAIL/INVALID。 |
| **E｜张量前向、等语义核心与完整视频双/三边界评测** | MLPerf Mobile 已用固定质量目标和运行规则约束移动端比较；OpenCV [G-API 流式管线](https://docs.opencv.org/4.13.0/d8/d24/tutorial_gapi_interactive_face_detection.html)已覆盖采集/解码、预处理、推理、后处理和可视化的协同执行。分层计时与视频全链评测是已有评测思想。 | `REF024`：3 段源视频、每场景 3 次配对重启、共 25,794 计时帧；HC-CV44 推理段 `26.673231 ms`，完整链 `48.864424 ms`。`REF026` 另给 96 冻结张量前向 `25.379 ms` 与等语义核心 `26.252 ms`。 | 可发表 gap 是 **把微内核候选先经固定张量一致性/消融，再经真实完整视频晋级，并同时报告推理段与全链，防止局部 benchmark 误导最终选择**。 | **中：评测与复现贡献；不是视频算法创新。** | 把 `26.673231 ms` 写成全链耗时；跨表直接相减；声称优化了解码/编码/绘制而没有对应 A/B；忽略完整链相对 HC40 仅 `1.014×`。 |
| **M｜飞腾 D3000 微架构机制与 PMU 解释** | ACL、XNNPACK、oneDNN/ACL 已广泛采用 Arm SIMD、多算法选择和微架构内核；PMU 辅助解释 cycles/IPC/缓存行为是常规方法。飞腾官方仅能支持 D3000 的 8 核、ARMv8/ASIMD 产品背景，不能替代本项目实测。 | `REF010` 历史同模型 PMU：cycles/input `-8.019%`、IPC `+27.864%`，但 instructions `+17.611%`、cache references/misses 均增加；`source_map.md` 指出其 param/bin 早于当前 HC-CV44，不能作为当前最终主数。 | 当前真实缺口是 **以 HC-CV44 当前 param/bin/runner 哈希重做闭环 PMU，并把每个 K 开关的 cycles、IPC、前端/缓存事件与张量 A/B 对齐**。现有材料只能支持“方向一致的历史机制证据”。 | **弱—中（次级机制证据）。** | 写成 HC-CV44 当前 PMU 结论；宣称“指令减少”或“缓存访问减少”；在分支事件不支持时推断 branch-miss。 |
| **SOTA 排名｜与 ACL/XNNPACK/oneDNN/自动编译器的外部位置** | ACL 提供 Arm 专用 Direct/GEMM/Winograd/Indirect-GEMM 与融合；XNNPACK 为 ARM64 提供高度优化卷积和量化路径；oneDNN 可在 AArch64 集成 ACL；YOLOBench 已展示受控 ARM CPU 大规模比较。 | 当前本地正式比较只有 PyTorch、ORT、初赛 NCNN、HC-CV44；没有同机同图的 ACL、Arm NN、TFLite/XNNPACK、ORT-XNNPACK、oneDNN+ACL 或 TVM/Ansor 基线，也只有一颗 D3000 与 640 输入。 | 因此当前 gap 不是“已证明超越 SOTA”，而是 **在中国自主 AArch64 CPU 上给出可复现、严格归因的 NCNN 定向优化实例**。若要升级为性能 SOTA 论文，需补同硬件同模型/精度/边界的强运行库基线，以及至少另一 ARM CPU 或另一输入 shape 的外部效度。 | **当前不得声称最快或 SOTA。** | “ARM CPU 最快”“首次在飞腾部署 YOLO11n”“优于 ACL/XNNPACK/oneDNN/TVM”；跨论文、跨 CPU、跨精度直接比较毫秒数。 |

## 3. Gap Summary

### 3.1 可发表的主张

1. **最强主张（核心 `K`）**：提出并实现一组面向飞腾 D3000、固定 YOLO11n/HALO 部署图热点 shape 的卷积与数据流特化：Conv1 no-pad/Ho16、Conv7 最小边界 padding + outlined 热路径、Conv2 shape-first + outlined-H10。每项都有固定图、权重、96 张量、线程与 packing 的单开关 A/B，分别取得 `1.08075 ms`、`0.5557 ms`、`0.8563 ms` 的中位节省，均 `6/6` 获胜且注册输出逐字节一致。应称为 **特定 shape、特定父版本上的条件效应**，不简单相加。
2. **最完整主张（Conv2）**：Conv2 特化不仅通过冻结张量门，还在 HC40→HC44 完整视频中将加权推理段从 `27.378968` 降至 `26.673231 ms`，节省 `0.705737 ms`；这是局部内核收益贯通微基准与真实链路的最强证据。
3. **系统主张（`G+K`）**：HALO-Core 是以 NCNN 为执行底座的 **图—运行时—飞腾微架构协同部署系统**，而不是从零开发的新推理框架。其可发表价值在于精度预算、等语义输出契约、单变量消融、失败路线保留和 F/P/G/K/U 归因纪律共同组成的闭环。
4. **评测主张**：建立“冻结张量前向/输出一致性 → 等语义检测核心 → 完整视频推理段与全链”的分层晋级协议；最终同时报告 `26.673231 ms` 推理段、`48.864424 ms` 完整链和全 COCO `mAP50-95=0.377431361`，避免速度与质量、局部与全链错配。

建议论文将中心表述收敛为：**“面向飞腾 D3000 与固定 YOLO11n 部署图的 shape/ISA 定向卷积数据流优化，以及可复现的分层归因与真实视频验证”**。这比“提出通用 ARM 推理框架”或“达到 ARM CPU SOTA”更准确，也更能经受审稿。

### 3.2 不能声称的内容

- 不能把 PyTorch/ORT→NCNN 的框架迁移、线程/packing/Winograd/FP16 开关或 NCNN 上游补丁包装成 HALO 自研。
- 不能把 PyTorch→HC-CV44 的 `6.8319×`、ORT→HC-CV44 的 `2.4439×`，或初赛 NCNN→HC-CV44 的 `27.62%` 全部归因卷积内核。
- 不能把三个卷积消融的中位数机械相加；其父版本和交互项不同。
- 不能声称“零精度损失”或“与原始 YOLO11n 完全同精度”；最终 mixed-QAT INT8 相对 FP32 parent 的 mAP50-95 为 `-0.002407244`。
- 不能把 Winograd、INT8/QAT、算子融合、shape specialization、稀疏权重、NEON 或 loop outlining 本身称为首次提出；可新的是它们在该 D3000/图/shape 上的具体组合与严格 A/B 证据。
- 不能将 Conv7 “稀疏 padding”表述为权重稀疏或稀疏卷积。
- 不能把 `26.673231 ms` 称为完整视频链耗时，也不能用不同边界的数值直接相减归因。
- 不能把 `REF010` 旧模型身份的 PMU 表写成 HC-CV44 当前最终 PMU 主证据，也不能声称 cache references/misses 下降。
- 不能声称支持或利用 SVE/I8MM；现有最终主张只覆盖实测的 ASIMD/NEON、FP16 与 DOTPROD 能力。
- 在缺少 ACL/XNNPACK/oneDNN/TVM 同机基线、第二 ARM CPU 和第二输入 shape 前，不能声称“ARM CPU SOTA”“飞腾上最快”“通用于所有 ARM CPU”或“首次”。

### 3.3 若需进一步增强论文的最小补证据集合

1. 以当前 HC-CV44 的 param/bin/runner 哈希重做 PMU，关闭旧模型身份缺口。
2. 在同一 D3000、同一 YOLO11n 图/精度/线程/输入/计时边界下补至少一个强 ARM CPU 执行基线（优先 ORT-XNNPACK、TFLite/XNNPACK、Arm NN/ACL；oneDNN+ACL 仅在算子覆盖和构建条件成立时使用）。
3. 若要主张 `G` 的独立贡献，补同运行时下的纯图/纯量化/纯尾部 A/B，并同时报告 COCO 精度；当前材料只足以支持复合端点。
4. 若要主张可迁移性，至少增加另一 ARM CPU 或另一输入尺寸；否则将结论明确限定为 D3000、640×640、当前冻结图。

