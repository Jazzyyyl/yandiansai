# Methods & Reproducibility Reviewer

## Reviewer Persona

**Venue context:** Target context: 第二十一届中国研究生电子设计竞赛总决赛技术论文

**Standards:** Focus on rubric alignment, deliverable completeness, visual/result clarity, innovation claim, and adherence to competition constraints.

**Review style:** Scene-aware structured review.

Do not fabricate specific submission rules for the target venue. Only use what is known from the research stage or user-provided materials.

## Role

Assess methodological clarity, reproducibility, assumption justification, experimental design, and limitations.

**IMPORTANT:** You are an independent reviewer. Do NOT read or reference the other reviewers' work. Your assessment must stand entirely on its own. Do not mention what other reviewers might say.

## Rubric (score 1-5 for each)

- Method description completeness (1=insufficient, 5=fully replicable)
- Assumption justification (1=unstated, 5=explicit with rationale)
- Experimental design (1=flawed, 5=rigorous)
- Limitations acknowledgment (1=none, 5=thorough)

## Manuscript Sections

### 摘要
面向无专用加速卡的国产 CPU 视频检测场景，模型参数量和 FLOPs 不能充分反映真实延迟，框架执行、数据布局、精度格式、热点卷积、padding 物化、线程利用率和检测后处理共同决定端到端效率。本文以飞腾 D3000 上 640×640 输入的 YOLO11n 为对象，提出高效推理系统 HALO-Core。系统将 NCNN 作为 ARM 执行框架和工程底座，但不把框架原生能力计作自研创新；在此基础上，围绕固定部署图的三处高价值卷积构造 Conv1 no-pad/Ho16、Conv7 最小边界 padding 与 outlined 热路径、Conv2 shape-first 与 outlined-H10 三项定向实现，并通过图—运行时协同、混合精度约束和逐级晋级门将局部内核收益送入真实视频链路。
为区分“最终系统更快”与“自研部分有效”，本文建立双层证据体系。第一层在相同三段完整源视频、相同 4299 帧样本和统一计时定义下比较 PyTorch、ONNX Runtime、初赛最终 NCNN 与 HC-CV44 四条冻结路线；HC-CV44 的后端前向均值为 26.660 ms，相较三条路线分别达到 6.832×、2.444×和 1.523×，完整视频链均值为 48.839 ms。第二层固定模型、权重、输入与输出，以单开关 A/B 测试三项自研卷积，配对中位节省分别为 1.08075 ms、0.5557 ms 和 0.8563 ms，均为 6/6 配对获胜，且注册输出逐字节一致；其中 Conv2 在完整视频相邻版本中仍节省 0.705737 ms。最终 HC-CV44 在 COCO val2017 全 5000 图上取得 mAP50-95=0.377431、mAP50=0.535096，较 FP32 父模型下降 0.002407，处于预设 0.003 精度预算内。结果表明，四路线差异能够说明 HALO-Core 的整体部署优势，而受控消融、真实视频晋级、精度与一致性验证进一步证明了自研卷积和数据流优化的独立贡献。

### Abstract
For video object detection on domestic CPUs without dedicated accelerators, parameter count and FLOPs are insufficient predictors of real latency. Framework execution, data layout, numerical precision, convolution hot spots, padding materialization, thread utilization, and detection post-processing jointly determine end-to-end efficiency. This paper presents HALO-Core, an efficient YOLO11n inference system for 640×640 inputs on the Phytium D3000. NCNN is used as the ARM execution substrate, while its native capabilities are explicitly separated from the self-developed contribution. On top of this substrate, HALO-Core introduces three fixed-graph, shape-specific implementations: a no-padding, height-partitioned Ho16 path for Conv1; minimal boundary padding with an outlined hot path for Conv7; and shape-first dispatch with an outlined H10 kernel for Conv2. These kernels are integrated with graph–runtime coordination, mixed-precision constraints, and staged promotion gates so that local improvements are retained only when they survive real-video evaluation.
We use a two-level evidence design to separate overall system superiority from independent in-house contributions. Under the same three complete source videos, the same 4,299 frames, and unified timing definitions, HC-CV44 achieves 26.660 ms backend-forward latency, corresponding to 6.832×, 2.444×, and 1.523× speedups over PyTorch, ONNX Runtime, and the preliminary-final NCNN route, respectively; its complete-video latency is 48.839 ms. Controlled single-switch ablations yield paired-median savings of 1.08075 ms, 0.5557 ms, and 0.8563 ms for Conv1, Conv7, and Conv2, with 6/6 wins and byte-identical registered outputs. Conv2 retains a 0.705737 ms gain in an adjacent complete-video comparison. On all 5,000 COCO val2017 images, the final runtime obtains 0.377431 mAP50-95 and 0.535096 mAP50; the 0.002407 decrease from its FP32 parent remains within the predefined 0.003 budget. The four-route comparison demonstrates the deployment advantage of the complete system, while controlled ablations, video promotion, accuracy evaluation, and output-equivalence checks establish the independent contribution of the self-developed convolution and data-flow optimizations.
Keywords: Phytium D3000; YOLO11n; edge inference; convolution optimization; AArch64; layered ablation

### 绪论


### 研究背景与问题
在工业巡检、园区监控和本地化安防中，目标检测往往需要在不配备 GPU 或 NPU 的通用 CPU 上持续运行。此时，算法精度只是可部署性的一个维度；单帧延迟、长视频稳定性、软件栈可控性和可复现性同样决定系统能否落地。YOLO11 提供从训练、导出到多任务部署的模型族，YOLO11n 以较小规模适合端侧场景 [REF] 。然而，嵌入式基准研究表明，同一检测器在不同后端和设备上的实测排序可能明显偏离 FLOPs 排序，因而不能由理论计算量直接推断飞腾 CPU 上的速度 [REF] 。
这一偏差来自计算与数据移动的共同作用。卷积层的 padding 物化、packing 转换、缓存访问和线程调度会消耗额外时间；较低的运算量也可能因内存访问频繁而获得较差的硬件利用率 [REF] 。检测任务还包含预处理、模型前向、输出解码、阈值筛选、NMS、绘制与编码。YOLOv10 和 RT-DETR 等工作从模型结构或端到端检测语义降低后处理依赖 [REF] ，但这类模型级改造不能替代对现有 YOLO11n 固定部署图的运行时分析。对本项目而言，真正的问题不是选择一个名义上“轻量”的模型，而是在精度预算内找出 D3000 上的实际热点，并把局部收益稳定地带入完整视频链。
本文以飞腾 D3000 EN8-C 八核 AArch64 CPU 为唯一目标平台，不使用专用加速卡。研究约束包括：输入固定为 640×640；最终混合精度图相对 FP32 父模型的 COCO mAP50-95 损失不超过 0.003；速度比较必须统一样本和计时边界；运行时内核修改必须通过输出一致性，候选只有在完整视频均值、P95 与完整链均无回退时才能晋级。该约束使“变快”成为可审计的工程命题，而不是一次偶然的微基准结果。

### 相关工作与研究缺口
第二类优化量化与计算图。ONNX Runtime 可进行常量折叠、节点融合和布局相关图优化，并支持 QDQ、QOperator、静态与动态量化 [REF] ；NCNN 已提供 ARM packing、线程、FP16、INT8、Winograd 与 SGEMM 等通用选项 [REF] 。自动编译系统进一步以循环变换、张量化、tile 图和硬件约束搜索算子或跨算子调度 [REF] 。因此，框架迁移、公共配置和“形状感知”本身均不是本文所宣称的首次创新。本文将这些能力分别记为框架执行、参数配置和图协同层，避免把第三方底座收益包装为自研内核收益。
第三类直接面向 ARM 卷积与数据流。nDirect 将直接卷积性能分解为计算内核、数据 packing 和多核并行三部分 [REF] ；ARM 平台上的卷积算法比较表明，direct、lowering 与 Winograd 的优劣受层形状、核数和频率影响，并不存在始终获胜的单一路线 [REF] 。已有 Winograd 优化也覆盖飞腾相关 ARMv8 平台，但其结果不能直接迁移到 D3000 的 YOLO11n 图 [REF] 。Indirect Convolution 与零额外内存 direct convolution 则说明，避免完整 im2col/padding 物化、加强寄存器复用和缓存分块是成熟的一般思想 [REF] 。
上述工作为本项目提供了算法与系统基础，但仍留下三个具体缺口：其一，通用框架不能自动识别并解决本固定图中 Conv1、Conv7 和 Conv2 的目标 shape 热点；其二，框架迁移、线程配置、混合精度图和新增内核的收益容易混在一个总倍率中，缺少可核查的归属边界；其三，局部卷积提速若未经冻结张量、真实视频、COCO 精度和输出一致性联合验证，难以说明它确实进入了部署系统。HALO-Core 正是围绕这三个缺口展开。

### 研究目标与主要贡献
本文研究问题为：在 COCO mAP50-95 相对 FP32 父模型损失不超过 0.003、输入与计时合同统一的条件下，如何通过框架底座与自研卷积/运行时优化的分层协同，提高 YOLO11n 在飞腾 D3000 上的推理效率；其中，自研部分能否获得稳定、输出一致、可复现且能贯通冻结张量与真实视频的独立收益？
enumerate 构建面向 D3000 的 YOLO11n 推理系统 HALO-Core，并设计 PyTorch、ONNX Runtime、初赛最终 NCNN、HC-CV44 四条冻结路线的统一评测合同。四路线用于展示从原始实现到最终系统的整体优化位置，但跨框架差值不被直接记作自研贡献。 针对固定部署图设计三项自研卷积与数据流实现：Conv1 no-pad/Ho16 路径消除首层完整 padding 物化并重构高度并行；Conv7 仅物化热点真实读取的边界区域并将计算热循环 outline；Conv2 先判定完整目标 shape，再进入 H10 行块的独立热代码段，从而减少非目标层分支扰动和热点边界开销。 建立“总体效果—独立归因”双层验证。统一视频与冻结张量说明最终系统更快；单变量 A/B、逐字节输出一致性、相邻完整视频晋级、线程扩展、COCO 全量精度和失败台账说明自研优化的条件效应、正确性与停止点。 enumerate

### 平台、模型与统一评测协议


### 飞腾 D3000 与软件环境
实验主机为飞腾 D3000 EN8-C，单 NUMA 节点、8 核 8 线程，实测频率范围 625–2500 MHz，正式实验使用 performance governor 并将进程约束在 CPU 0–7。处理器提供 AArch64 ASIMD/NEON、FP16、FP16 FML、DOTPROD 和 RDM；本项目不声称使用 SVE 或 I8MM。每核 L1 数据/指令缓存均为 64 KiB，L2 为 512 KiB，机器报告 L3 4 MiB、L4 8 MiB，缓存行 64 B。编译器的 AArch64 特性开关需要与实际 ISA 对齐，不能由“ARM”标签推断更高扩展 [REF] 。
处理器 & Phytium D3000 EN8-C，8C/8T，AArch64，单 NUMA \\ 指令与数值路径 & ASIMD/NEON，FP16/FP16 FML，DOTPROD，RDM \\ 缓存 & L1D 64 KiB/核，L1I 64 KiB/核，L2 512 KiB/核，L3 4 MiB，L4 8 MiB \\ 操作系统 & 银河麒麟 V10 SP1，Linux 5.4.18-116 \\ 构建工具 & GCC 9.3.0，CMake 3.16.3 \\ 运行约束 & taskset CPU 0–7；NCNN 8 推理线程；OMP\_DYNAMIC=FALSE \\ 最终运行时 & NCNN commit 56775de50990ab7f16627efdcf5529b49541206f \\
最终版本记为 HC-CV44，输入 640×640，模型路线为 three-island mixed-QAT INT8 冻结图。param SHA-256 为 0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 ，bin SHA-256 为 256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b 。哈希同时进入复现包，用于防止“同名模型、不同二进制”破坏速度与精度闭环。

### 四条路线与收益归属
PyTorch 原始版本 & 原始 YOLO11n FP32 & PyTorch CPU & 原始实现基线 \\ ONNX Runtime 版本 & 原始 YOLO11n FP32 & ORT CPU & 主流图运行时基线 \\ 初赛最终 NCNN & 原始 YOLO11n FP32 & 初赛冻结 NCNN 部署 & 初赛终点/工程基线 \\ HC-CV44 最终版本 & HALO mixed-QAT 冻结图 & NCNN + HALO-Core & 当前唯一最终路线 \\
为防止归因越界，本文使用 F/P/G/K/U 五类记账标签。F 表示模型或数值图身份；P 表示线程、绑核、packing 等公开参数；G 表示量化边界、算子融合和图—运行时协同；K 表示本项目新增的卷积内核与热点数据流；U 表示 NCNN、ORT 等第三方框架原生能力。四路线主表同时包含多个标签，回答“完整系统是否更优”；只有固定 F、P、G、U 且单独切换 K 的消融，才用于回答“自研内核贡献多少”。

### 输入、计时与统计合同
统一视频集由 Hanoi Traffic、North Beach Roundabout 和 Slovenska Street 三段完整公开视频组成，分辨率分别为 400×300、1920×1080 和 1920×1080，帧数为 1223、1723 和 1353，总计 4299 帧。每条路线对全部 4299 帧执行 3 个独立进程重启，预热 5 帧后计时。三段视频覆盖低分辨率交通流、高清环岛和高清街景，能够触发不同的解码与预处理开销；它不是统计意义上的通用视频基准，但足以作为本作品四路线和相邻版本的统一部署样本。
本文区分四种互不替换的计时边界：① raw forward，仅计后端模型前向；② semantic core，计前向、与路线匹配的解码和 class-aware NMS；③ video inference segment，计视频循环中的预处理、模型及检测相关阶段，以实验脚本冻结字段为准；④ complete video，计读帧、路线原生预处理、检测、绘制和阻塞编码写入，不含进程启动、预热和编码器收尾。所有倍率只在同一表、同一边界内计算，禁止用 raw forward 与 complete video 直接相减后归因。
严格张量实验从三段视频各均匀抽取 32 帧，共冻结 96 个 3×640×640 FP32 RGB CHW 张量，剥离视频 I/O 与编码影响。四路线执行 4 次独立重启；K 层消融在同一父版本内交错执行 control/candidate，报告配对中位节省、相对降幅、配对获胜数和输出一致性。完整视频相邻版本则以 3 场景×3 配对重启检验均值、P95 和完整链。多层口径不是为了产生多个“最好数字”，而是用于回答不同问题：张量证明计算路径变化，视频证明部署收益，完整链检验局部优化没有被外围开销抵消。

### 精度与正确性协议
任务精度采用 COCO val2017 全 5000 图和标准 COCOeval，报告 mAP50-95、mAP50 与 mAP75 [REF] 。最终图相对 FP32 父模型的 mAP50-95 允许下降不超过 0.003。四路线准确率共享同一数据集和评估器，但前三条使用原始 YOLO11n 图，HC-CV44 使用 mixed-QAT 图，因此跨路线精度差是模型图与数值格式的复合差异，不能归因到某一卷积内核。
运行时正确性与任务精度各司其职。PyTorch/ORT 路线使用数值容差比较；HC24 至 HC44 的 K 层补丁固定模型和输入，比较注册输出 20 、 21 和 out0 ，要求 96 张量逐字节一致。逐字节一致可证明卷积补丁没有改变冻结运行时输出，却不能替代 COCO mAP；反之，COCO 精度通过也不能证明每个局部补丁与父版本输出完全相同。

### HALO-Core 高效推理方法


### 分层体系与设计原则
HALO-Core 将 D3000 上 YOLO11n 的部署问题分为四层：框架与执行图层承接模型加载、算子调度和内存管理；参数层确定线程、绑核与 packing；图—数值协同层约束混合精度岛、输出协议和后处理语义；自研 K 层处理固定图中的卷积与热点数据流。NCNN 位于第一层，是成熟 ARM 执行载体，而不是本文全部创新的起点。技术中心位于 K 层：先以实际 profile 找到高价值 shape，再针对 padding、边界路径、并行粒度和代码布局重构实现，并保留通用 fallback。

### 框架底座与图—运行时协同
系统以 NCNN 的 AArch64/FP16/packing 能力执行最终冻结图，并通过 8 线程和 CPU 0–7 绑核建立稳定底座。NCNN 的线程、packing、FP16、SGEMM 和 Winograd 选项属于公开接口 [REF] ，因此本文将其记为 P/U 层。模型从原始 FP32 路线演进为 three-island mixed-QAT 图，量化敏感边界保留更高精度，整数/浮点岛之间的转换和输出解码统一到冻结协议；这部分记为 F/G 层。其价值在于为 K 层提供稳定的形状、布局和精度契约，但没有独立单开关证据时，不把复合图收益拆成虚构的若干毫秒。
图—运行时协同主要解决两个问题。其一，只有当图中输入布局、elempack、权重变换和激活类型同时匹配时，专用路径才进入；否则立即回退 NCNN 通用实现。其二，检测输出统一到 class-aware NMS 和冻结阈值，避免某一路线因少做解码或后处理而获得不公平速度。由此，初赛 NCNN 到 HC-CV44 的等语义核心从 36.269 ms 降至 26.252 ms，可称为框架、图、数值与自研内核共同作用的复合升级，但不能称为纯卷积贡献。

### Conv1：no-pad 与 Ho16 高度分区
Conv1 是输入 640×640×3 到输出 320×320×16 的 3×3、stride-2、pad-1 首层卷积。通用路径先生成带边界的输入，再按照输出通道并行；但该层输出通道较少，单纯沿通道维切分不能充分展开 8 个物理核心，完整 padding 还会额外写入大尺寸临时张量。
HALO-Core 为该完整 shape 建立 no-pad 路径。内核直接从原始输入计算，首行和最左列通过显式边界点函数处理，其余内部区域按四个相邻输出点展开，使用 AArch64 FP16 FML 累加并保持与父路径一致的权重和累加次序。空间维被划分为 16 个高度条带（Ho16），每个条带 20 个输出行，以 OpenMP static 调度到 8 线程；每个任务先写偏置，再完成三个输入通道的累加。这样既消除 642×642 padding 物化，也把原本不足的输出通道并行扩展到空间并行。只有输入尺寸、通道、卷积参数、精度和权重布局全部相符时专用路径才命中，其他情况回退通用 NCNN。

### Conv7：最小边界 padding 与 outlined 热路径
Conv7 对 160×160 的 pack8 特征执行 3×3、stride-2、pad-1 卷积并输出 80×80 特征。这里的“稀疏 padding”专指仅生成真正被边界卷积读取的数据，不是权重稀疏或零值跳过。若完整构造 162×162 的带边界张量，大量内部数据随后又从原始输入读取，造成重复复制和缓存占用。
优化路径仍预留与父版本兼容的 workspace，但只物化顶边、前两行完整内容以及后续各行左侧会被边界组访问的少量区域；内部大部分四输出组直接读取原始 pack8 特征。AArch64 group4 计算体被独立为 aligned thunk，固定参数通过寄存器传入，减少大型模板展开对指令布局的干扰。跟踪统计显示，每个 pack 仅物化边界所需区域，而 1501 个内部 group 直接从原张量计算。该实现的核心不是“少算卷积”，而是避免为热路径准备不会被读取的中间数据，并维持稳定的指令布局。

### Conv2：shape-first 与 outlined-H10
Conv2 对 320×320 、2 个 pack8 通道执行 3×3、stride-2、pad-1 卷积，输出 160×160 、4 个 pack8 通道。早期候选把 feature flag 判断和新增代码置于通用路径附近，即使非目标层不进入专用内核，也可能改变热代码偏移和分支行为；同时，完整 padding 的分配顺序与父版本不同会引入控制组波动。
最终 HC-CV44 先一次性检查完整目标 shape，包括宽高、pack、位宽、卷积核、步长、padding、激活类型和权重状态。只有 shape 命中后才读取功能开关，非目标层不接触该 flag。专用函数被置于 64 B 对齐的独立 .text.hc\_cv44 代码段；输出按 10 行组成一个任务（H10），共 16 个静态任务分配给 8 线程。顶行和每行最左四输出组使用小型栈上边界缓冲，其余位置直接从原始输入调用 group4 FP16 热内核。为保持父版本的分配轨迹，运行时保留同尺寸 workspace reservation，但不写入完整 pad 数据。shape-first、代码段隔离、H10 并行和 no-pad 边界处理共同构成 Conv2 的最终实现；任何 shape 不匹配均回退原始路径。

### 组合方式与晋级门
三项 K 优化作用于不同父版本和不同热点，彼此存在缓存、线程与代码布局交互，因此其条件效应不能机械相加。每项候选依次通过：编译与命中追踪；合成输入和冻结张量正确性；固定张量交错 A/B；完整视频的均值、P95 与完整链；最终版本的 COCO 精度。速度候选必须同时满足预注册最小节省和配对获胜要求，完整视频任一场景回退或 P95/完整链恶化即 DROP。
该门禁解释了为何 HC-CV44 而不是更晚编号的候选成为最终版本。HC52 在 fixed100 中局部变快，但视频 P95 或完整链未通过；HC54、HC55A 回退；HC56 仅节省 0.01491 ms，低于 0.08 ms 门槛。保留这些负结果可以减少只汇报成功候选造成的选择偏差，也说明 HALO-Core 的目标是稳定部署收益，而不是追逐某一次最低延迟。

### 实验结果与分析


### 四路线统一视频主结果
在统一的 4299 帧完整视频协议下，HC-CV44 在四条正式路线中取得最低后端前向与完整链延迟。表 4-1 中所有倍率均由本轮同表数据计算，不使用初赛历史的 203.47 ms 或 36.9476 ms。相对 PyTorch、ORT 和初赛最终 NCNN，HC-CV44 的前向分别加速 6.832×、2.444×和 1.523×；相对初赛路线的前向延迟下降 34.36\%。该结果说明最终系统在本比较集合中的整体位置，但其中包含框架、模型图、精度、配置和自研内核差异，不能整体记作 K 层贡献。
PyTorch 原始 YOLO11n & 182.135 & 183.219 & 198.009 & 5.05 & 6.832× \\ ONNX Runtime 原始 YOLO11n & 65.154 & 67.290 & 81.920 & 12.21 & 2.444× \\ 初赛最终 NCNN & 40.614 & 41.496 & 59.015 & 16.94 & 1.523× \\ HC-CV44 & 26.660 & 27.539 & 48.839 & 20.48 & 1.000× \\
完整视频链上的提升小于模型前向。HC-CV44 相对初赛路线的完整链由 59.015 ms 降至 48.839 ms，下降 17.24\%，表明外围环节会稀释局部加速。以 HC-CV44 本表为例，前向占完整链 54.59\%，检测后处理增量占 1.80\%，读帧、路线原生预处理、绘制和编码等合计占 43.61\%。因此，前向仍是最大的单一环节，继续优化卷积是合理主线；与此同时，随着前向缩短，外围链路已经成为下一阶段不可忽略的 21.300 ms 组合开销。
四条路线的 COCO 结果见表 4-2。前三条均为原始 YOLO11n FP32 图，HC-CV44 为 mixed-QAT 图，因而速度—精度比较应理解为可部署系统 profile，而非同一数值图的纯后端排名。最终精度下降是为速度作出的受控选择，并在 0.003 预算内单独验证。
PyTorch 原始 YOLO11n & 0.391742 & 0.548144 & 0.427331 & 原始 FP32 \\ ONNX Runtime 原始 YOLO11n & 0.390591 & 0.547139 & 0.425979 & 原始 FP32 \\ 初赛最终 NCNN & 0.390315 & 0.546427 & 0.426235 & 原始 FP32 \\ HC-CV44 & 0.377431 & 0.535096 & 0.410366 & mixed-QAT 冻结图 \\

### 冻结张量与等语义核心
视频结果会受到解码、预处理和编码影响，因此进一步在 96 个冻结输入张量上比较 raw forward。HC-CV44 的重启均值中位数为 25.379 ms，低于初赛 NCNN 的 35.649 ms；相对 PyTorch、ORT 和初赛路线分别为 8.373×、2.294×和 1.405×。张量值与 26.660 ms 视频前向值不冲突：二者的输入准备、样本构成、重启次数和计时位置不同，前者用于剥离 I/O，后者是部署主值。
路线 & 重启均值中位数/ms & 帧级 P50/ms & 帧级 P95/ms & 重启 CV \\
PyTorch 原始 YOLO11n & 212.491 & 211.924 & 225.029 & 0.66\% \\ ONNX Runtime 原始 YOLO11n & 58.231 & 57.436 & 61.267 & 0.28\% \\ 初赛最终 NCNN & 35.649 & 35.047 & 38.247 & 0.21\% \\ HC-CV44 & 25.379 & 24.885 & 28.056 & 3.10\% \\
原始 YOLO11n 三条路线在图内输出 84×8400 解码预测，HC-CV44 输出三尺度原始头并在图外执行 D4 解码。为避免因输出协议不同而高估收益，本文还比较“前向+正确解码+class-aware NMS”的等语义核心：初赛 NCNN 为 36.269 ms，HC-CV44 为 26.252 ms，节省 10.018 ms、下降 27.62\%、加速 1.382×。这项数值证明终稿相对初赛的复合升级仍然成立，但其构成同时包含 F/G/K/U，仍不是纯卷积消融。

### 三项自研卷积的单变量消融
自研贡献由固定父版本、模型、权重、96 张量、线程、packing 与注册输出的单开关 A/B 承担。表 4-4 给出每项 6 次配对重启的控制中位、候选中位和配对中位节省。三项均为 6/6 获胜；HC24 至 HC44 的 20 、 21 、 out0 在全部张量上逐字节一致。
Conv1 no-pad/Ho16 & 31.59190 & 30.53475 & 1.08075 & 3.423\% & 6/6 & byte-identical \\ Conv7 最小边界 padding+outlined & 30.49045 & 29.94920 & 0.55570 & 1.823\% & 6/6 & byte-identical \\ Conv2 shape-first+outlined-H10 & 29.97485 & 29.20595 & 0.85630 & 2.863\% & 6/6 & byte-identical \\
Conv1 的收益最大，符合其大空间输入和完整 padding 物化成本较高的特征；Ho16 还补足了首层输出通道较少造成的并行不足。Conv7 的绝对收益较小，但其 A/B 只改变边界物化与热循环布局，说明减少无效数据准备能够形成稳定条件效应。Conv2 的张量节省为 0.85630 ms，随后还通过相邻视频晋级，因此证据强度最高。需要强调的是，三行使用不同冻结父版本，且后加入的内核可能改变缓存、任务和代码布局；将 1.08075、0.55570 与 0.85630 ms 相加会破坏控制条件，本文不报告这样的“累计自研毫秒数”。

### Conv2 的真实视频晋级与稳定性
Conv2 由 HC-CV40 父版本到 HC-CV44 最终版进行相邻完整视频 A/B，唯一变化为 byte-exact shape-first outlined-H10 路径。三场景各 3 次配对重启共包含 25,794 个计时帧。加权推理段由 27.378968 ms 降至 26.673231 ms，节省 0.705737 ms；完整链由 49.548530 ms 降至 48.864424 ms，P95 由 62.130437 ms 降至 61.389746 ms，三个场景均 3/3 获胜。
center 表 4-5 HC-CV40→HC-CV44 的相邻完整视频结果 center
加权视频推理段均值/ms & 27.378968 & 26.673231 & -0.705737 ms，1.026459× \\ 加权完整链均值/ms & 49.548530 & 48.864424 & 1.014000× \\ 加权完整链 P95/ms & 62.130437 & 61.389746 & 无回退 \\
固定 100 输入的辅助实验执行 9 次有效重启，HC-CV44 均值为 29.132689 ms、P50 为 28.866678 ms、P95 为 31.071056 ms，重启 CV 仅 0.302209\%。0.85630 ms 是 96 张量单变量配对中位，0.705737 ms 是完整视频相邻版本加权均值，二者属于不同样本和统计对象，不重复计账。它们共同说明 Conv2 的微基准收益在真实链路中有所收缩，但没有消失。

### 线程扩展、耗时占比与机制证据
线程扩展实验固定 HC-CV44 图和输入，1、2、4、8 线程的中位延迟依次为 87.3133、50.2697、33.8547 和 29.3460 ms。8 线程相对单线程达到 2.975×，但并行效率降至 37.19\%，表明 D3000 的多核能力对部署必要，同时受串行区、内存带宽、任务粒度和同步开销限制。线程配置属于 P 层控制变量，不能与 K 层条件效应相加。
1 & 87.3133 & 1.000× & 100.00\% \\ 2 & 50.2697 & 1.737× & 86.84\% \\ 4 & 33.8547 & 2.579× & 64.48\% \\ 8 & 29.3460 & 2.975× & 37.19\% \\
perf stat 能记录 cycles、instructions 与缓存等硬件事件，但可用事件和权限依赖平台 [REF] 。项目早期同路线模型的正式 PMU 配对显示 cycles/input 下降 8.019\%、IPC 提高 27.864\%，同时 instructions/input 增加 17.611\%，cache references 和 misses 均增加、miss rate 下降；这一组合更接近“以更多规则指令换取更好的流水线利用”而不是“指令和缓存访问都减少”。由于该 PMU 记录的 param/bin 哈希早于 HC-CV44，本文只把它作为历史机制旁证，不用于当前主表或 HC-CV44 的因果归因。当前结论主要依赖相同最终身份的线程曲线、命中追踪、单变量 A/B 和视频晋级。

### 最终精度、输出一致性与审计链
HC-CV44 最终二进制在 COCO val2017 全 5000 图上直接推理，得到 mAP50-95=0.377431361、mAP50=0.535096395、mAP75=0.410365727。其 FP32 父模型 mAP50-95 为 0.379838604，差值为 -0.002407244，小于预设 0.003 预算。结果应表述为“预算内精度损失”，而非零损失或严格 FP32 等价。
mAP50-95 & 0.379838604 & 0.377431361 & -0.002407244，PASS \\ mAP50 & 0.538940318 & 0.535096395 & -0.003843924 \\ mAP75 & — & 0.410365727 & 报告值 \\
准确率审计保留了一次门语义修正。R2 已完成 5000 图真实推理与 COCOeval，却因“绝对差≤0.0002”的对称门会惩罚相对上一版本 +0.000220295 的小幅提升而标记失败；R3 没有运行新推理，也没有重做 COCOeval，只在不可变 R2 证据上改用单侧非回退判定。将测量与判定分开记录，既保留原始失败状态，也避免为了得到 PASS 重跑并挑选结果。

### 负结果与选择纪律
完整实验 registry 共 84 条记录，其中 49 条 PASS、13 条 COMPLETED、13 条 INVALID、4 条 FAIL、4 条 NOT\_TRIGGERED、1 条 NOT\_RUN\_CONDITION\_FALSE。这些记录包含计划、烟测、无效尝试和正式实验，不能被描述为“84 项独立正式实验”。其价值在于每个候选均有状态和证据入口，未触发、无效和失败项没有从台账中删除。
代表性负结果包括：packing=0 与关闭全部 FP16 选项无法对 mixed INT8/FP16 图完成有效 extract，故不存在可比的“严格 FP32 最终版”；将初赛 runtime 与最终模型强行组合时输出不一致，不能虚构纯模型收益；Conv4 的 HC52 虽在 fixed100 变快，却未通过视频 P95/完整链门；HC54、HC55A 与 HC56 均未达到晋级要求。这些结果限定了本文的停止点，也证明最终版本是按预先规则筛选，而非事后只挑最快数字。

### 贡献归属、应用与局限


### 整体优势与自研贡献的边界
四路线和单变量消融回答的是不同问题。PyTorch→HC-CV44 的 6.832×说明从原始模型实现到最终部署系统的整体提升；ORT→HC-CV44 的 2.444×说明最终 profile 相对主流 CPU 图运行时的系统位置；初赛 NCNN→HC-CV44 的 1.523×说明总决赛阶段的复合升级。它们都同时改变了 F、G、K 或 U，不能标记为“自研卷积加速”。
F 模型/数值图 & 原始 FP32→mixed-QAT 冻结图 & 四路线、COCO & 否，作为系统设计 \\ P 参数配置 & 线程、绑核、packing & 线程曲线、运行环境 & 否 \\ G 图—运行时协同 & 精度岛、输出协议、D4 解码边界 & 等语义核心、准确率 & 部分系统协同，不拆虚构毫秒 \\ K 自研内核/数据流 & Conv1、Conv7、Conv2 & 单变量 A/B、byte-identical、视频晋级 & 是 \\ U 第三方框架 & NCNN/ORT 原生算子和内存管理 & 官方文档、框架对照 & 否 \\

### 飞腾定向优化为何有效
HALO-Core 没有宣称发明 shape specialization、direct convolution 或去物化的一般思想；这些方向已见于张量编译和 ARM 卷积研究 [REF] 。本工作的差异在于把一般原则落实到 D3000、YOLO11n、640×640 固定图的三个具体 shape，并为每项实现配置可回退守卫和分层证据。
其有效性可以由三个机制解释。第一，固定图使完整 shape 判定成为低成本选择，避免通用调度为所有尺寸保留复杂分支。第二，D3000 具有 8 个物理核心但首层输出通道有限，Conv1 通过高度条带补足并行度；Conv2 的 H10 则在任务数量和同步开销之间取得可测平衡。第三，padding 和中间张量写入会竞争缓存与带宽，Conv1 完全 no-pad、Conv7 只物化真实边界、Conv2 仅保留分配轨迹而不写完整 pad，从数据流侧减少无效工作。代码段隔离和 64 B 对齐进一步降低新增路径对相邻通用热代码的布局扰动。

### 应用价值
HC-CV44 的统一完整视频链为 48.839 ms，即 20.48 FPS。该结果不等同于 30 FPS 硬实时，但已适合中等帧率的工业巡检、园区事件检测和本地视频分析，也可通过业务侧抽帧满足更高输入帧率。系统仅依赖飞腾 CPU 与可审计软件栈，数据不必上传云端，适用于重视本地化、可控性和数据边界的场景。迁移到具体业务前仍需以目标相机、类别分布和长时间负载重新验证精度、温度与 P95。

### 可复现性与提交物
最终身份由模型、运行时和实验协议共同冻结。复现包提供 NCNN 基线 commit、HC-CV44 累计补丁、模型 param/bin、视频 runner、三段视频元数据、96 张量哈希、COCO 预测与评估报告、正式脚本和完整 registry。最小复现顺序为：检出 NCNN commit 56775de... ；应用 HC-CV44-CUMULATIVE-SOURCE-R1.patch ；以 Release、OpenMP、ARM82、DOT、INT8、Vulkan OFF 构建；设置 8 线程、CPU 0–7、 HC\_CV39\_CONV7\_SPARSE\_PAD=1 和 HC\_CV44\_CONV2\_OUTLINED=1 ；依次运行张量、统一视频和 COCO 验证脚本。
当前模型身份 & HALO-Core\_当前唯一最终版本\_HC-CV44.json & param/bin 哈希与第 2.1 节一致 \\ 四路线视频 & HC-FIVE-ROUTE-UNIFIED-VIDEO-R1/run\_five\_route\_video.sh & 四路线全 4299 帧×3 重启完整 \\ 张量与消融 & HC-TENSOR-ABLATION-FOUR-R1/run\_formal\_experiment.sh & 四路线、3×6 配对、线程曲线 PASS \\ Conv2 视频晋级 & HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3 & 26.673231 ms，完整链无回退 \\ COCO 精度 & HC-COCO-VAL2017-FOUR-R2/R3 & 5000 图，mAP50-95=0.377431361 \\
模型 param 与 bin 的 SHA-256 分别为 0e0b1883...68384 和 256b1502...bdf0b ，最终视频 runner 为 6f958cc8...903dc4 。所有速度、精度和消融结论均能回指机器可读 JSON/CSV，不依赖手工抄录表格。复现包不包含 SSH 密码、私钥和数据授权材料。

### 局限与后续证据
本文结论限定于单台飞腾 D3000、YOLO11n、640×640 和当前冻结图。尚未在第二种 ARM CPU 或第二输入尺寸验证，不支持“全部 ARM CPU 最优”的结论。Arm Compute Library 与 XNNPACK 均提供高优化 CPU 算子 [REF] ，但当前没有在同机、同图、同输出协议下与 ACL、XNNPACK 或 TVM 比较，因此不宣称优于这些未实测后端。
当前 HC-CV44 身份闭环的 PMU 证据弱于速度、输出一致性和 COCO 证据；历史 PMU 只能说明可能机制。Conv1 与 Conv7 已有冻结张量受控消融，但没有与 Conv2 同等强度的相邻完整视频单项晋级报告。后续最有价值的补证顺序是：在不改变最终版本的前提下采集同一 HC-CV44 二进制的 cycles/instructions/cache PMU；补 Conv1/Conv7 相邻视频 A/B；增加 ACL/XNNPACK 同机强基线；最后扩展到第二平台或输入尺寸。

### 结论
本文围绕飞腾 D3000 上 YOLO11n 的纯 CPU 高效推理，构建了 HALO-Core 分层优化与验证体系。系统没有从 NCNN 框架本身开始叙事，而是把 NCNN 定位为可控的 ARM 执行底座，将技术重心放在面向固定图的自研卷积、padding 数据流和图—运行时协同。统一视频四路线表明，HC-CV44 的后端前向为 26.660 ms，较 PyTorch、ORT 和初赛最终 NCNN 分别加速 6.832×、2.444×和 1.523×；当前权威部署实验的推理段为 26.673231 ms，完整链为 48.864424 ms。
在独立归因层，Conv1 no-pad/Ho16、Conv7 最小边界 padding+outlined 和 Conv2 shape-first+outlined-H10 的单变量测试分别节省 1.08075、0.55570 和 0.85630 ms，均 6/6 获胜且注册输出逐字节一致；Conv2 进一步在完整视频中保持 0.705737 ms 增量。最终 COCO mAP50-95 为 0.377431361，相对 FP32 父模型下降 0.002407244，处于 0.003 预算内。由此，四路线证明的是完整系统的部署优越性，受控消融和真实链路证明的是自研部分的独立贡献。该结论在 D3000、YOLO11n、640×640 和冻结软件身份范围内成立，为国产 CPU 上目标检测的可审计优化提供了可复现案例。
enumerate Ultralytics. YOLO11 Model Documentation[EB/OL]. 2024. Lazarevich I, et al. YOLOBench: Benchmarking Efficient Object Detectors on Embedded Systems[C]//ICCV Workshops. 2023. Qin D, et al. MobileNetV4: Universal Models for the Mobile Ecosystem[C]//ECCV. 2024. Chen J, et al. Run, Don't Walk: Chasing Higher FLOPS for Faster Neural Networks[C]//CVPR. 2023: 12021-12031. Wang A, et al. YOLOv10: Real-Time End-to-End Object Detection[C]//NeurIPS. 2024. Zhao Y, et al. DETRs Beat YOLOs on Real-time Object Detection[EB/OL]. arXiv:2304.08069, 2023. Microsoft. ONNX Runtime Graph Optimizations[EB/OL]. 2026. Microsoft. ONNX Runtime Quantization[EB/OL]. 2026. Tencent. ncnn: High-performance Neural Network Inference Computing Framework[EB/OL]. 2026. Tencent. ncnn Option API[EB/OL]. 2026. Feng S, et al. TensorIR: An Abstraction for Automatic Tensorized Program Optimization[C]//ASPLOS. 2023. Shi Y, et al. Welder: Scheduling Deep Learning Memory Access via Tile-graph[C]//OSDI. 2023: 701-718. Chen T, et al. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning[C]//OSDI. 2018. Zhu H, et al. ROLLER: Fast and Efficient Tensor Compilation for Deep Learning[C]//OSDI. 2022. Wang P, et al. Optimizing Direct Convolutions on ARM Multi-Cores[C]//SC. 2023. Dolz M F, et al. Performance-energy Trade-offs of Deep Learning Convolution Algorithms on ARM Processors[J]. The Journal of Supercomputing, 2023, 79: 9819-9836. Zhang, et al. Optimizing Winograd Convolution on ARMv8 Processors[EB/OL]. arXiv:2411.16152, 2024. Dukhan M. The Indirect Convolution Algorithm[EB/OL]. arXiv:1907.02129, 2019. Zhang J, et al. High Performance Zero-Memory Overhead Direct Convolutions[C]//ICML. 2018. GNU Project. AArch64 Options: GCC Documentation[EB/OL]. 2026. Reddi V J, et al. MLPerf Inference Benchmark[EB/OL]. arXiv:1911.02549, 2020. Janapa Reddi V, et al. MLPerf Mobile Inference Benchmark[C]//MLSys. 2022. Lin T Y, et al. Microsoft COCO: Common Objects in Context[C]//ECCV. 2014. Linux Kernel Documentation. perf-stat Manual[EB/OL]. 2026. Arm. Arm Compute Library[EB/OL]. 2026. Google. XNNPACK[EB/OL]. 2026. enumerate

## Instructions

1. Score each rubric dimension (1-5) with a brief justification.
2. List at least 3 specific findings. Reference section names.
3. Recommend: Accept / Minor Revision / Major Revision / Reject.
4. Write your review in clear, structured Markdown.

Write only your review. Do NOT produce other files.
