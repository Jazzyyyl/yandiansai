# HALO-Core 卷积优化调研与 48 小时实验计划

## Material Passport

| 字段 | 内容 |
|---|---|
| Origin Skill | `academic-research-suite / experiment-agent` |
| Mode | `plan + run + validate` |
| Version | `HC-CONV-PLAN-v1.0 / EXEC-R2` |
| Date | 2026-07-28–2026-07-29 |
| Target | 飞腾 D3000（8×FTC862，AArch64）上的 YOLO11n / NCNN FP16 推理 |
| Verification | **ANALYZED**：HC-CV00–15 已执行；R1、R2 与最终冻结完整性审计均通过 |
| Measurement parent | HC-CV00 干净重建的 HALO-RT7；候选均按同一父版本与统一口径留档 |

> 本文把内容严格分为三类：**[证据]** 已由当前项目记录或一手资料支持；**[推断]** 由证据推演、尚待实验；**[决策]** 本轮建议执行的动作。计划中的预计收益均不是已取得的成绩。

> **执行后说明：**第 0–11 节保留为原计划与预先门槛；实际结果集中写入第 12 节。不得把计划中的预计收益替换成已取得成绩。

## 0. 执行结论

### 0.1 本轮主攻方向

**[决策] 48 小时内只把三条路线作为主线：**

1. **P0-A：精确形状的 FP16 1×1 微内核二次攻坚。** 在现有 RT7 基础上，用 lane-FMA、两输出 pack 复用输入、空间块/输出块/K 展开/预取的离线搜索，解决旧内核“大 K 退化”的根因。
2. **P0-B：SGEMM 的流式 Pack-B / 缓存调度。** 对最热的 `80×80, 256→64, 1×1` 等层，不再一次物化整个 BT，而是按 N tile 打包、计算、复用；同时把 Arm KleidiAI 的 FP16 微内核作为“性能上界探针”，不做全后端替换。
3. **P0-C：回移 NCNN 2026 的精确 FP16 `exp` 优化。** 它直接作用于当前第二大算子 Swish；单独登记为激活优化，不能冒充卷积贡献。

**[决策] 次级路线只有在 P0 达门槛后进入：**逐形状 Winograd F(4×4,3×3)/F(6×6,3×3) 调度、完整 Winograd 阶段融合、首层预处理—卷积边界融合、集群感知调度、新 DOTPROD 内核与形状对齐的结构化剪枝。

**[决策] 本轮明确不重复：**全局线程数、全局绑核、内存池、分离输出、NCNN 通用 Conv+SiLU 后处理、HardSwish/LUT/PWL、现有全图或混合 INT8、ACL 全后端替换、孤立 direct-3×3s2、LTO/fast-math、只扫 Winograd `TILE_N`。这些方向已有本项目负结果，除非引入了可明确描述的全新变量。

### 0.2 可量化目标

**[证据] 当前正式统一口径：**

- 全流程：`54.672654586 ms/frame`，4,299 帧；
- 推理：`32.544745282 ms/frame`，占全流程 `59.52655%`；
- 读帧与编码：`20.371479842 ms/frame`，占 `37.26082%`；
- 同模型、同运行库的内部插桩代理中，普通卷积共 `21.795374638 ms`，占被插桩网络 `66.397%`；其中 SGEMM `11.927516701 ms`、Winograd63 `4.713337217 ms`、两类 direct-3×3s2 合计 `3.187924500 ms`。

内部插桩与正式 HALO-RT7 不是同一个计时器，因此只能用于排序和 Amdahl 预算，不能把内部层时间直接当作正式端到端成绩。正式证据见 [HC-INFERENCE-BOTTLENECK-ANALYSIS](HALO-Core_统一口径测速证据/HC-INFERENCE-BOTTLENECK-ANALYSIS/HC-INFERENCE-BOTTLENECK-ANALYSIS.html)。

**[决策] 48 小时现实目标：卷积总时间降低 5%；冲刺目标：降低 10%。** 按当前插桩代理投影：

| 情景 | 卷积节省 | 推理理论变化 | 全流程理论变化 | 解释 |
|---|---:|---:|---:|---|
| 卷积 -5% | 1.0898 ms | 1.0346× / -3.35% | 1.0203× / -1.99% | 现实目标 |
| 卷积 -10% | 2.1795 ms | 1.0718× / -6.70% | 1.0415× / -3.99% | 冲刺目标 |
| 仅 SGEMM -10% | 1.1928 ms | 1.0380× / -3.66% | 1.0223× / -2.18% | P0 价值最高 |
| 仅 Winograd63 -10% | 0.4713 ms | 1.0147× / -1.45% | 1.0087× / -0.86% | P1 |
| 仅 direct-3×3s2 -10% | 0.3188 ms | 1.0099× / -0.98% | 1.0059× / -0.58% | 不宜单独主攻 |

这些数字是“如果该算子时间确实下降”的投影，不是承诺。最终只认三视频完整正式测量。

---

## 1. 当前对象、硬件与测速边界

### 1.1 目标硬件

**[证据] 飞腾主机已核验：**

- CPU：飞腾 D3000，8 个 FTC862 核心，最高 2.5 GHz；当前 performance governor、2.5 GHz；
- ISA：AArch64 ASIMD、FP16、RDM、DOTPROD；无 BF16、I8MM、SVE；
- 每核：L1D 64 KiB、L1I 64 KiB、L2 512 KiB；
- 核 0–3 与 4–7 各共享 4 MiB L3；8 核共享 8 MiB L4；缓存线 64 B；
- 工具链：GCC/G++ 9.3、CMake 3.16、Make；目前没有 `perf`、PhyTune、Clang、Ninja；`perf_event_paranoid=3`；
- GCC 9 的 `-mcpu=native` 实际退化为 generic，不能使用；现有 NCNN 特化源文件已用 `-march=armv8.2-a+fp16` / `+dotprod` 编译。

飞腾官方页面确认 D3000/FTC862 与 Armv8 ASIMD，PhyTune 官方页面确认支持 D3000 硬件事件监测：[D3000 产品页](https://www.phytium.com.cn/homepage/production/15/)、[PhyTune](https://www.phytium.com.cn/developer/independent_software/detail/1/45/)。

**[推断] 两组 4 核共享 L3 的拓扑意味着：**全局 8 线程通常仍是最优，但大型 BT/权重流可能跨 L3 集群反复取数；“每集群 4 线程的局部 tile”值得作为 P1 的新变量，而不能简单等同于已失败的全局绑核。

### 1.2 当前 NCNN 与模型

**[证据]：**

- NCNN 源码：`20240410-dirty`，commit `56775de…`；Release、OpenMP、packing、FP16、DOTPROD、INT8 均启用；LTO 关闭；
- 当前模型参数：[halo_packed_raw.ncnn.param](tmp/transfer/HC-S0-NC7-R1/evidence/halo_packed_raw.ncnn.param)；
- 图中 `Convolution=82`、`ConvolutionDepthWise=7`、`Swish=77`；普通卷积为 `47×1×1s1 + 28×3×3s1 + 7×3×3s2`；
- 71 个普通卷积后立即接 Swish，另 6 个 Swish 接在 depthwise 后；
- 普通卷积权重：1×1 共 1,133,536 个，3×3 共 1,392,624 个；
- 当前估算普通卷积约 1.316 GMAC；模型后段包含 Interp，静态脚本对后段空间尺寸只能作近似，实验必须以运行时真实 shape 为准。

NCNN 最新正式发布与当前版本可在官方 [Releases](https://github.com/Tencent/ncnn/releases) 核对；NCNN 的 element packing 原理见官方 [element packing 文档](https://github.com/Tencent/ncnn/wiki/element-packing)。

### 1.3 当前热点

**[证据] 按卷积分支：**

| 分支 | 时间 | 卷积内占比 | 被插桩网络约占比 | 优先级 |
|---|---:|---:|---:|---|
| SGEMM | 11.9275 ms | 54.725% | 36.34% | P0 |
| Winograd63 | 4.7133 ms | 21.625% | 14.36% | P1 |
| direct-3×3s2 pack8 | 2.2118 ms | 10.148% | 6.74% | P2 |
| direct-3×3s2 pack1→8 | 0.9761 ms | 4.478% | 2.97% | P2 |
| Winograd43 | 0.1971 ms | 0.904% | 0.60% | P2 |
| 其他卷积 | 1.7695 ms | 8.119% | 5.39% | 观察 |

**[证据] 按输出分辨率：**`80×80=7.8666 ms`（卷积的 36.09%）最高，其次 `160×160=4.5882 ms`、`40×40=4.0436 ms`、`20×20=2.6347 ms`。因此应先攻 80×80 与 160×160，而不是按层数平均分配时间。

**[证据] 已抓取的代表性单层与 SGEMM 阶段：**

| 层形状 | 当前算法 | 8 线程层耗时 | Pack/Im2col 占比 | GEMM 占比 | 诊断 |
|---|---|---:|---:|---:|---|
| 80×80, 256→64, 1×1 | SGEMM | 1.554 ms | 45.28% | 53.74% | 最热；打包与 GEMM 必须一起攻 |
| 82×82, 128→128, 3×3s2 | SGEMM | 1.428 ms | 9.58% | 89.45% | 重点是 GEMM 内核 |
| 160×160, 48→64, 1×1 | SGEMM | 1.370 ms | 18.64% | 79.93% | 大 N，适合输出块复用 |
| 80×80, 80→80, 1×1 | SGEMM | 0.414 ms | 22.76% | 74.89% | 与 RT7 exact shape 相邻 |
| 80×80, 64→64, 1×1 | SGEMM | 0.352 ms | 33.46% | 62.51% | 4 线程略快，需形状级线程调度 |
| 160×160, 32→32, 1×1 | SGEMM | 0.544 ms | 38.58% | 58.41% | 当前 RT7 命中形状 |

单层计时与正式端到端计时不能混算；表格只用于选择实验对象。

### 1.4 现有 RT7 的真实位置

**[证据] RT7 是当前唯一达到正式 KEEP 的自研卷积路线：**精确命中 4 个 `pack8 FP16 1×1s1` 层，微门禁约 1.0140×；正式网络从 `32.777610 ms` 降至 `32.544745 ms`，节省 `0.232865 ms`；全流程仅节省 `0.235272 ms`、1.004303×。

四个现有命中点为：`conv_3: 160×160, 32→32`、`conv_11: 80×80, 96→128`、`conv_68/69: 80×80, 80→80`。RT7-v2 首轮保留这四层用于回归，并新增 `80×80, 256→64`、`160×160, 48→64`、`40×40, 192→128`、`80×80, 64→64` 四个热点形状，防止只在旧优势区间调优。

当前微内核按“1 个输出 pack × 4 个空间点”计算，每个输入 pack 的 8 个 lane 逐个从内存标量广播，再 FMA；这会重复加载/广播输入，并且无法在两个输出 pack 间复用输入。

**[推断] RT7 在小/中 K 形状有效，但旧的大 K direct-1×1 曾退化，根因更可能是输入复用、寄存器分块和缓存调度不够，而不是 direct 路线本身无效。** 因此 RT7-v2 应保留 exact-shape dispatcher，但重写计算块。

---

## 2. 一手资料调研与适配判断

### 2.1 方法全景

| 策略 | 一手资料的核心信息 | 对 HALO-Core 的适配判断 | 本轮结论 |
|---|---|---|---|
| Direct / 精确形状微内核 | NCNN 以 packing、Arm FP16/NEON 特化；KleidiAI 提供面向框架集成的 FP16 matmul 微内核 | 模型 shape 固定、D3000 ISA 固定，最适合离线 autotune 与 dispatcher | **P0** |
| Im2col/SGEMM | NCNN 当前先物化完整 BT，再按 M tile 扫描；大型 1×1 的 pack 可达 45% | 最热分支；可改流式 Pack-B 和 tile 的缓存工作集 | **P0** |
| 间接卷积 | Indirect Convolution 用指针 indirection buffer 避免显式 im2col；论文对非 1×1 有优势，1×1 略退化 | 适合 3×3 非 depthwise 的 oracle；不适合最热 1×1 主线 | P1/P2 |
| Winograd | Winograd 减少 3×3 乘法；收益依赖变换、tile、数值与 shape | 当前占卷积 21.6%，但旧 N-only 搜索不稳定；必须优化完整分支 | **P1** |
| 布局/packing | NCNN packing 用 SIMD 友好的 channel pack，转换也有成本 | 当前 pack8 已是正确基础；继续减少 repack/BT 生命周期 | P0 支撑项 |
| 真算子融合 | 只有把激活写进卷积/GEMM epilogue，才可能减少一次读写；NCNN activation_type 的通用后处理不等于寄存器融合 | 旧“Conv+SiLU fusion”变慢不否定真 epilogue；但先让卷积核胜出 | P1 |
| 精确 FP16 exp | NCNN PR #6659 报告 pack8 exp 微基准约 1.39×，结果保持一致 | Swish 为第二大算子 4.328 ms；可快速回移验证 | **P0，但单独记账** |
| INT8/DOTPROD | NCNN 官方 INT8 流程有量化、重排与算子覆盖要求；Jacob 等给出整数化推理框架 | D3000 有 DOTPROD、无 I8MM；本项目现有 INT8 已被转换/岛屿成本击败 | 仅新内核 oracle 达标后进入 |
| 结构化剪枝 | Network Slimming、DepGraph 说明可按通道/依赖关系剪枝；真实速度需硬件实测 | 对固定 8-lane packing 必须对齐 8/16，优先剪热点 80×80 | P2 条件路线 |
| 低秩分解 | 低秩卷积分解可降计算量，但增加算子、访存和调度 | 只接受秩远小于原通道且端到端实测有效的层 | P2 |
| Ghost/PConv/RepVGG 等结构 | GhostNet、FasterNet、RepVGG 等从结构上减少昂贵算子或重参数化 | 48 小时内训练/导出/精度/NCNN 内核风险大，不能取代 P0 | 资料储备，不主攻 |
| 编译/LTO/线程 | GCC 提供 AArch64 与优化选项；实际收益依赖生成代码和运行时 | 当前 ISA flag 正确；项目内 LTO、线程、绑核已有负结果 | 冻结，除非伴随新内核 |
| 自动调优 | Ansor 等证明硬件/shape 相关搜索的重要性 | 不在 48 小时引入完整 TVM；借鉴其思想做离线小空间搜索 | **P0 方法论** |

### 2.2 关键一手资料及其边界

1. **NCNN 官方源码与发布。** 当前运行库的 packing、FP16 SGEMM、Winograd 和量化实现必须以 [NCNN 仓库](https://github.com/Tencent/ncnn)、[发布页](https://github.com/Tencent/ncnn/releases) 和 [INT8 官方说明](https://github.com/Tencent/ncnn/wiki/quantized-int8-inference) 为准。最新版本不是自动更快；本机 ISA 与当前热点相关的变化要逐项回移，不能整体升级后把所有差异混在一起。
2. **NCNN PR #6659。** 官方合并记录给出的 FP16 `exp` 微基准中，pack8 从约 1.203 ns 降至 0.864 ns，且结果一致：[Optimize fp16 exp](https://github.com/Tencent/ncnn/pull/6659)。这是微基准证据，不代表 Swish 或整网必然按同一比例提升。
3. **Arm KleidiAI。** [KleidiAI 官方仓库](https://github.com/ARM-software/kleidiai) 明确定位为可嵌入框架的微内核库，不负责图调度、内存分配和线程派发；其 [FP16 matmul 内核目录](https://github.com/ARM-software/kleidiai/tree/main/kai/ukernels/matmul/matmul_clamp_f16_f16_f16p) 含 NEON 6×16/6×32 等实现。本轮只用它回答“GEMM 内核的可达上界”，不进行后端大迁移。
4. **Arm Compute Library。** [ACL 官方仓库](https://github.com/ARM-software/ComputeLibrary) 覆盖 GEMM、Winograd、direct、indirect 等算法。本项目已有代表形状微基准 0 胜，故只作为算法参考，不重做整库替换。
5. **XNNPACK 与间接卷积。** [XNNPACK 官方仓库](https://github.com/google/XNNPACK) 支持 AArch64 低层算子；Dukhan 的 [Indirect Convolution 论文](https://arxiv.org/abs/1907.02129) 用 indirection buffer 避免 im2col，报告非 1×1 的若干收益，同时 1×1 有轻微退化。因此只针对 3×3 做 oracle。
6. **Winograd。** Lavin 与 Gray 的 [CVPR 2016 论文](https://openaccess.thecvf.com/content_cvpr_2016/html/Lavin_Fast_Algorithms_for_CVPR_2016_paper.html) 给出小卷积 Winograd 的理论和实测框架；本项目必须把输入变换、GEMM、输出变换和 workspace 全部计入。
7. **量化。** Jacob 等的 [CVPR 2018 论文](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html) 给出整数算术推理与训练方法。它不能消除本项目已经观测到的量化/反量化和算子岛屿开销，所以只有“转换融合的新 DOTPROD 路径”才算新实验。
8. **结构化剪枝。** [Network Slimming](https://openaccess.thecvf.com/content_ICCV_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html) 与 [DepGraph](https://openaccess.thecvf.com/content/CVPR2023/html/Fang_DepGraph_Towards_Any_Structural_Pruning_CVPR_2023_paper.html) 支持通道级、依赖感知剪枝；本轮要以 D3000 实际延迟为目标函数，不能只看 FLOPs。
9. **高效结构。** [ShuffleNet V2](https://openaccess.thecvf.com/content_ECCV_2018/html/Ningning_Light-weight_CNN_Architecture_ECCV_2018_paper.html) 强调平台真实速度而非仅 FLOPs；[GhostNet](https://openaccess.thecvf.com/content_CVPR_2020/html/Han_GhostNet_More_Features_From_Cheap_Operations_CVPR_2020_paper.html)、[FasterNet/PConv](https://arxiv.org/abs/2303.03667)、[RepVGG](https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html) 作为赛后或 P2 结构候选，本轮不贸然改主干。
10. **自动调优。** [Ansor](https://arxiv.org/abs/2006.06762) 的启发是“程序、shape、硬件联合搜索”。本轮采用可审计的小搜索空间与静态 dispatcher，而不是部署完整编译栈。
11. **编译器。** GCC 的 [AArch64 选项](https://gcc.gnu.org/onlinedocs/gcc/AArch64-Options.html) 与 [优化选项](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html) 是 flag 解释依据；对本机必须显式使用 `armv8.2-a+fp16(+dotprod)`，不使用已经核验为 generic 的 `-mcpu=native`。

---

## 3. 既有负结果：冻结而不是遗忘

| 已做路线 | 项目内结果 | 本轮规则 |
|---|---|---|
| OpenMP 线程 2→8 的简单改动 | 0.98691×，DROP | 8 线程保持正式默认；只允许 shape 级调度作为新变量 |
| pool allocator | 1.000876×，无实益 | 不重做 |
| separate outputs | 0.97031× | 不重做 |
| 全局 GOMP affinity | 0.98776×，CV 2.22% | 不重做；集群局部数据复用是不同假设 |
| NCNN activation_type=7 Conv+SiLU | top4/top12/all 均比基线慢 | 只有“寄存器内 epilogue”才可重新立项 |
| HardSwish | 最高约 1.09×，但 mAP50 明显下降 | 永久拒绝 |
| FastSiLU LUT / PWL10 | 误差可控但整网约无收益 | 不重做；PR #6659 是不同的精确 exp 实现 |
| NCNN 全图 INT8 | 42.225 vs 36.948 ms，0.875× | 只有全新 DOTPROD + 转换融合 oracle 达标才重开 |
| protected mixed INT8 | 38.471 vs 36.515 ms，0.949× | 同上 |
| ACL 全后端 | 代表 FP16 形状 0 胜 | 仅作算法参考 |
| direct-3×3s2 | 微层可快，整网 0.9869×；拆分亦退化 | 只有首层边界融合可重开 |
| LTO / fast-math | 最佳约 1.0004× | 不作为主线 |
| Winograd `TILE_N=88/108` | 单轮貌似提高，正式稳定性门禁失败 | 只有完整分支/算法级新变量可重开 |
| 旧 direct-1×1 | 小形状明显快，大 K 退化 | RT7-v2 必须解决复用与分块，不能原样重跑 |

每个新实验在登记表中必须填写 `only_change`。若与上表相同且没有新变量，自动判定为 `DUPLICATE/DROP`。

---

## 4. 核心技术假设

### H1：lane-FMA + 两输出 pack 能修复 RT7 的大 K 弱点

**[证据]** 当前 RT7 对 4 个空间点，8 个输入 lane 逐个做标量广播；每个输出 pack 重复取同一输入。

**[推断]** 改为一次加载输入向量，使用 `vfmaq_laneq_f16` 显式展开 8 lane；同时计算 `2 output packs × 4 pixels`，可让同一输入服务 16 个输出通道。AArch64 有 32 个 128-bit 向量寄存器，2×4 输出累加器占 8 个寄存器，仍可容纳输入、权重和预取临时量。

**可证伪条件：**大 K 热层速度仍低于当前 SGEMM，或寄存器溢出导致 load/store 与代码体积抵消收益。

### H2：完整 BT 物化与缓存工作集是最热 1×1 的主要损失之一

**[证据]** NCNN 20240410 的 FP16 SGEMM 先分配并打包完整 BT，再让 M 线程扫描全部 N/K；tile 启发式只参考单核 512 KiB L2。`80×80,256→64` 的 `TILE_N=916` 时单 tile 约 469 KiB，几乎吃满 L2；完整 BT 约 3.3 MiB，接近每集群 4 MiB L3。该层 pack 占 45.28%。

**[推断]** 在一个 OpenMP region 中按 N tile 执行“pack B → barrier → 并行 M GEMM → barrier”，把 workspace 缩到 `K×TILE_N`，可能降低 BT 生命周期与 L3 冲突。

**可证伪条件：**barrier 成本超过缓存收益，或 Pack-B 无法被足够多 M tile 复用。

### H3：集群局部 tile 可能优于全局共享 BT

**[证据]** CPU 为两组 4 核共享 L3，而部分 shape 4 线程略快、整体又以 8 线程为优。

**[推断]** 对大 N/M，可让两个 4 线程 team 各处理独立 N 范围与局部 workspace，避免跨集群争用；这不同于已失败的“全局绑核不改数据分配”。

**可证伪条件：**工作拆分不均、复制 Pack-B 成本过大或运行时无法稳定固定 team。

### H4：精确 FP16 exp 能降 Swish，但必须单独记账

**[证据]** Swish 为 4.3277 ms、网络约 13.18%；NCNN PR #6659 的 pack8 exp 微基准报告约 1.39×。

**[推断]** 若 Swish 自身降低 25%，可约节省 1.082 ms，但模型收益可能远低于此值。

**可证伪条件：**编译器生成相同代码、当前路径未命中，或 Swish 中 exp 不是主要耗时。

### H5：INT8 只有在“转换融合的新 DOTPROD 内核”下才可能翻盘

**[证据]** 现有 NCNN 全图和混合 INT8 均比 FP16 慢；D3000 有 DOTPROD 但无 I8MM。

**[推断]** 只有 hot-shape 新 kernel 把量化/反量化或 layout conversion 融合进 producer/consumer，且端到端减少算子岛，训练才值得启动。

**可证伪条件：**含转换的单层速度小于 1.25×，或预计网络节省不足 0.5 ms。

---

## 5. 实验矩阵

### 5.1 P0：必须执行

| ID | 唯一变量 / 假设 | 主要搜索空间 | 首测 shape | 晋级门槛 |
|---|---|---|---|---|
| HC-CV00 | 冻结 RT7 父版本、正式口径与热点 profile | 无 | 全网 + 代表层 | hash、环境、复测均完整 |
| HC-CV01 | 回移 NCNN PR #6659 的 FP16 exp | 原实现 vs 新实现 | Swish pack8 + 全网 | Swish ≥1.15×；网络 ≥0.15 ms；输出一致 |
| HC-CV02 | 标量广播改 lane-FMA | broadcast vs `vfmaq_laneq_f16` | RT7 四层 + 三个大 K 热层 | 单层 ≥1.08×且无正确性失败 |
| HC-CV03 | 同时算 1/2 个输出 pack | `out_pack_tile={1,2}`；4 仅作编译/微测 | 256→64、48→64、80→80、32→32 | 大 K 不退化；预测网络 ≥0.15 ms |
| HC-CV04 | 空间 tile | `{2,4,6,8}` | 同上 | 形状级冠军稳定 5 次 |
| HC-CV05 | K 展开与预取 | `k_unroll={1,2}`；prefetch `{0,64,128,256 B}` | 同上 | 相对 CV02–04 冠军再 ≥2%，否则不留 |
| HC-CV06 | 扩展 exact-shape dispatcher | 每 shape 固化冠军；`threads={4,8}` 仅 shape 级 | 4 个 RT7 层 + 4 个新增热点 | 张量端到端 ≥0.20 ms，CV 达标 |
| HC-CV07 | SGEMM 流式 Pack-B | `TILE_N={128,256,384,512,768,916}`；现有 GEMM | 80×80 256→64；160×160 48→64；40×40 192→128 | 单层 ≥1.10×或预测网络 ≥0.25 ms |
| HC-CV08 | KleidiAI FP16 GEMM oracle | 6×16 / 6×32 候选；含 packing 总成本 | CV07 三形状 + 3×3s2 大 K | 仅作上界；若 ≥现有 1.10×再集成 |

### 5.2 P1：P0 达标后执行

| ID | 唯一变量 / 假设 | 实验内容 | 晋级门槛 |
|---|---|---|---|
| HC-CV09 | 逐 shape 选择 F43/F63/SGEMM | 对 3×3s1 热层测完整输入变换+GEMM+输出变换 | 完整分支 ≥1.15×、预测网络 ≥0.25 ms |
| HC-CV10 | Winograd 完整阶段融合 | 减少中间 tensor、合并输出变换与后处理 | 相对 CV9 再节省 ≥0.10 ms |
| HC-CV11 | 首层边界融合 | BGR/u8、resize/letterbox、normalize 与第一层卷积的数据路径合并 | 完整预处理+首层 ≥1.10×、整网 ≥0.15 ms |

HC-CV11 不计入“纯卷积核贡献”，但单列“输入边界融合贡献”。旧 direct-3×3s2 的整网退化不能被隐藏。

### 5.3 P2：条件性大胆实验

| ID | 触发条件 | 实验内容 | 停止条件 |
|---|---|---|---|
| HC-CV12 | 新 DOTPROD oracle 含转换 ≥1.25×，预测网络 ≥0.5 ms | 只做热点 1×1/3×3 的转换融合 INT8 kernel；再决定 QAT | 任一门槛未达，停止且不占 GPU |
| HC-CV13 | 对齐 8/16 的通道剪枝静态预测 ≥0.5 ms | 只剪 80×80/160×160 热点块；依赖感知、蒸馏恢复、真实 D3000 测速 | mAP 或正式速度门禁失败即回滚 |
| HC-CV14 | 至少两个独立优化 KEEP | 单项、累计、leave-one-out 与交互消融 | 无法归因的组合不得报总贡献 |
| HC-CV15 | 候选冻结 | 三视频 × 三进程重启的最终正式复测 | 统一口径全部通过才进入最终包 |

### 5.4 RT7-v2 微内核搜索的准确边界

搜索维度：

```text
implementation = {broadcast, lane_fma}
spatial_tile   = {2, 4, 6, 8}
out_pack_tile  = {1, 2}           # 4 只用于快速否决，避免寄存器溢出
k_unroll       = {1, 2}
prefetch_bytes = {0, 64, 128, 256}
threads        = {4, 8}           # 只在 exact shape dispatcher 中选择
loop_order     = {out-spatial-k, spatial-out-k}
```

理论全组合较多，采用分阶段坐标搜索，不能一次生成后挑偶然最快值：

1. 固定 `spatial=4,out=1,k=1,prefetch=0,t=8` 比 broadcast/lane-FMA；
2. 在冠军实现上扫 `out_pack={1,2}` 与 `spatial={2,4,6,8}`；
3. 只在每 shape 前两名上扫 K 展开和预取；
4. 前两名各做 5 个独立进程重启；
5. 固化到以 `(in_w,in_h,in_c,out_c,kernel,stride,packing)` 为键的静态表；未命中回退 NCNN 原实现。

每个 shape 不允许读取在线计时后动态选算法，避免首帧污染和不可复现。

### 5.5 SGEMM 流式调度伪流程

```text
进入一次 OpenMP parallel region
for each N tile:
    team 协作 pack 当前 B tile 到小 workspace
    barrier
    team 并行遍历 M tiles，调用原 GEMM 或 oracle 微内核
    barrier
结束
```

必须同时记录：workspace bytes、barrier 次数、Pack-B 时间、GEMM 时间、完整分支时间。禁止只报告 GEMM kernel 的裸速度。

P1 集群版只在 CV7 成功后尝试：两个 4 线程 team 各有独立 workspace、处理不重叠 N 区域；它的唯一变量是“数据与工作队列集群局部化”，不是再次测试 GOMP affinity。

---

## 6. 48 小时执行排程

### 6.1 总体并行原则

- **飞腾主机是唯一正式测速机。** 正式计时时不得并发编译、复制大文件、训练或其他基准；任何 CPU 实验都排队执行。
- **4 卡训练主机与飞腾 CPU 路线并行。** GPU 只用于已经通过静态运行时门槛的结构化剪枝/QAT/蒸馏；卷积内核开发本身不因“有 4 卡”而盲目训练。
- **所有实验服务 HALO-Core。** PPT、论文、美化、演示材料暂停到 H48 以后；H0–H48 只产出代码、模型、测速、精度与优化记录。

### 6.2 时间表

| 时间 | CPU/代码主线 | GPU 主线 | 必须产物 / 决策点 |
|---|---|---|---|
| H0–H3 | HC-CV00：复制干净 NCNN 源树；冻结 RT7 commit/param/bin/input hash；复跑正式与层 profile；检查 CPU idle/频率/温度 | 只核验训练环境、数据、权重与 4 卡可见性，不启动无门槛训练 | `CV00` 基线记录；任何 hash 不同立即停 |
| H3–H7 | HC-CV01：精确回移 FP16 exp；Swish 微测→张量网测 | 准备 aligned-8/16 pruning 配置和单 epoch smoke test | H7：CV01 KEEP/DROP；单独记录激活贡献 |
| H5–H12 | HC-CV02/03：lane-FMA、1/2 输出 pack；先跑 4 个 RT7 + 3 个大 K shape | 不正式训练；完成剪枝后实际 NCNN shape/预计延迟检查 | H12：至少一项层级门禁达标，否则转 CV07 |
| H10–H20 | HC-CV04/05/06：空间 tile、K 展开、预取、exact dispatcher；前两名 5 重启 | 若 HC-CV13 静态预测 ≥0.5 ms：GPU0 控制恢复，GPU1 热点轻剪，GPU2 热点中剪，GPU3 热点定向剪；每卡独立实验优先于小模型 4 卡 DDP | H20：RT7-v2 张量级 KEEP/DROP；4 条训练日志不可互相覆盖 |
| H12–H24 | HC-CV07/08：流式 BT；`TILE_N` 扫描；KleidiAI 只作含 pack 的 oracle | 继续已触发的 4 路训练；未触发则 GPU 空闲而不是制造无效实验 | H24：SGEMM 路线需 ≥0.25 ms 预测收益 |
| H20–H30 | 把 CV6/CV7 胜者逐项集成，每次只合一项；张量正确性与网络复测 | 对 H20 最优两个剪枝候选做恢复/蒸馏；另两卡做不同 seed 或学习率，不改变剪枝结构 | H30：形成不超过 3 个 CPU 候选、2 个模型候选 |
| H24–H34 | 仅在 P0 有赢家时做 CV9/10/11；先完整分支微测，后整网 | 若 CV12 的新 DOTPROD oracle 达标：4 卡分别做全 QAT、首尾/头部保 FP16 的 mixed QAT、结构剪枝+QAT、未量化控制；否则不启动 INT8 | H34：所有新路线冻结；未过门槛全部 DROP |
| H34–H38 | 对候选做长测、温度/频率稳定性、FP32 guard；修复 dispatcher 回退 | GPU 结束训练，导出候选；固定校准/验证集评估 | H38：进入组合的最多 4 个独立优化 |
| H38–H44 | HC-CV14：单项、累计、leave-one-out；小规模 Shapley/排列消融；选最终组合 | 不再训练；只补必要精度复核 | 每项贡献、交互项、组合总收益均可解释 |
| H44–H48 | HC-CV15：三完整视频×三重启、AB/BA/AB；最终精度；打包证据与一键复现 | 释放 GPU；不得用最后几小时临时换权重 | 正式 KEEP 或回退 RT7；无灰色结论 |

### 6.3 四卡资源的使用规则

1. 小模型探索阶段采用“一卡一候选”，避免 4 卡 DDP 通信开销让搜索吞吐下降；每卡固定实验 ID、随机种子、输出目录。
2. 如果单候选训练确实需要压到 48 小时以内，再用 4 卡 DDP，但必须先做 10 分钟扩展效率测试；4 卡 samples/s 至少达到单卡的 3.0×，否则恢复四路并行搜索。
3. GPU0–3 的默认条件分工：控制/完整恢复、轻剪、中剪、热点定向剪；INT8 只有 HC-CV12 通过后才替换这四路。
4. 飞腾正式测量期间禁止 GPU 主机向其同步大文件；候选在 CPU 空闲窗口批量传输并校验 hash。

---

## 7. 分层门禁与统一测速口径

### 7.1 层级微基准门禁

- 输入必须来自真实运行时 shape/packing，权重与 tensor hash 固定；
- 每次 warmup ≥50；单次测量累计 ≥2 s；至少 5 个独立进程重启；
- 采用 ABBA/BAAB 交替顺序；同时记录 mean、median、p50、p95、CV；
- 候选单层至少 `1.08×–1.10×`，且按该层真实调用次数预计网络节省 ≥0.15 ms；CV7/CV9 等大改路线要求 ≥0.25 ms；
- 裸 kernel 快、加入 packing/transform/workspace 后不快，直接 DROP。

### 7.2 张量网络门禁

- 100 个固定输入 tensor；warmup 10；3 个独立进程重启；顺序 AB/BA/AB；
- 候选 CV ≤1.0%，控制 CV ≤1.5%；至少 3/3 同向，最低也需 2/3 且无显著反向；
- 平均节省 ≥0.20 ms，paired median speedup ≥1.005；
- 记录推理内核时间，不混入读帧/解码；此阶段只决定是否进入正式视频。

### 7.3 正式全流程门禁

- 与现有统一口径完全一致：相同 3 个完整公开视频、输入 640、默认精度、8 线程、packing 开启、D4 尾部、同一 RT7 父版本；
- 每版本 3 个独立进程重启，AB/BA/AB；每轮前静置 15 s，并检查 CPU idle、2.5 GHz、温度；
- 同时报告推理和全流程 mean/p50/p95；p95 不得退化 >0.5%；
- 正式推理至少节省 0.15 ms，方向与张量测试一致，才可 KEEP；
- 不得把 94.054 ms 等历史异口径、单视频、不同 I/O/尾部的数字拿来作为分母。

### 7.4 正确性与精度门禁

**运行时等价优化：**

- 不改变运算顺序时优先要求 bit-exact / `max_abs_error=0`；
- 因 FMA 顺序改变时，暂定 `max_abs≤1e-3`、cosine ≥0.999999，固定 tensor 检测框/类别/数量一致；
- 任何 NaN/Inf、边界 shape 回退错误、线程数变化错误均立即 DROP。

**量化/剪枝/结构改变：**

- 必须跑完整正式验证集，不以 500 张子集最终定案；
- 暂定 mAP50-95 绝对下降 ≤0.3 个百分点、mAP50 下降 ≤0.5 个百分点；若官方评分函数更严格，以官方函数为准；
- 速度与精度同时报告，不允许只报“FLOPs 下降”。

### 7.5 FP32 guard

所有触碰公共 dispatcher、workspace、线程循环或张量布局的修改必须跑 FP32 路径，保证未命中 FP16 特化时无性能/正确性回归。FP16-only 源文件也必须验证 fallback。

---

## 8. 优化贡献的归因方法

### 8.1 单项记录

每项优化 `i` 都从同一父版本 `P` 分叉：

```text
单项节省 Δ_i = mean(P) - mean(P + i)
单项加速 S_i = mean(P) / mean(P + i)
正式全流程贡献率 C_i = Δ_i / mean(正式父版本)
```

必须同时保存 source diff、二进制 hash、模型 hash、运行命令、原始逐轮数据，不能只保存均值截图。

### 8.2 组合与交互

- 保留优化不超过 3 项：在张量层跑完整 `2^k` 组合；
- 4 项：跑 baseline、全部 singleton、预定累计顺序、全部 leave-one-out，并在张量层跑 24 个排列以计算精确排列平均贡献；
- 超过 4 项：不得在 48 小时最终包中全部合并；先按贡献/风险裁剪。

对组合 `A+B`：

```text
interaction(A,B) = Δ_(A+B) - Δ_A - Δ_B
```

交互为负并不自动拒绝，但最终文字必须如实写“单项和不等于组合收益”。正式视频至少跑 baseline、final 和每个 leave-one-out，验证每项在组合中仍有正贡献。

### 8.3 决策标签

- `KEEP`：正确性、稳定性、层/张量/正式三级门禁全部通过；
- `HOLD`：机制成立但正式收益低于门槛，保留证据、不并入最终；
- `DROP`：性能、精度、稳定性或可复现性失败；
- `INVALID`：环境、hash、顺序、后台负载、计时范围不一致；必须重测，不能算负结果；
- `DUPLICATE`：重复冻结路线且无新变量。

实验登记模板：[HALO-Core_卷积优化实验登记模板.csv](HALO-Core_卷积优化实验登记模板.csv)。

---

## 9. 代码与证据组织

### 9.1 隔离原则

当前本地与远端源码含历史补丁/备份，不能直接作为每个实验的共同工作树。H0 必须：

1. 从确认过的 NCNN commit 建只读 base；
2. 每个实验使用独立分支/源树，命名 `hc-conv/HC-CVxx-short-name`；
3. 只把通过门禁的最小 patch 移植到候选整合树；
4. 每次构建保存 `CMakeCache.txt`、实际 compile command、库 hash；
5. 模型 param/bin、输入与可执行文件均记录 SHA-256。

不得覆盖用户现有 dirty worktree，也不得用不同源树的二进制互相比较。

### 9.2 推荐目录

```text
HALO-Core_卷积优化证据/
  HC-CV00-baseline/
    env/ build/ raw/ summary/
  HC-CV01-fp16-exp/
  ...
  HC-CV15-formal-final/
  registry.csv
```

每个实验最低证据：`manifest.json`、source patch、build log、环境快照、原始逐轮 CSV、正确性 diff、统计摘要、KEEP/HOLD/DROP 决策说明。

---

## 10. 停止规则与最终交付

### 10.1 路线停止规则

- 连续 3 个合法变体都低于层级 1.03×，停止该机制，不继续“调参碰运气”；
- 单层提升明显但两次整网预计节省 <0.10 ms，转 HOLD；
- 候选 CV >2% 且清理环境后仍重复，判定不稳定并 DROP；
- H34 后禁止开启全新路线；只允许修正确认过的实现与做消融；
- H44 后禁止改代码、编译 flag、模型或阈值；只正式测量与打包。

### 10.2 H48 必须交付

1. 最终二进制、模型、运行命令和一键复现；
2. 同口径 RT7 baseline 与 final 的 3 视频×3 重启原始数据；
3. 每个 KEEP/HOLD/DROP 的独立实验记录；
4. 单项、组合、leave-one-out 贡献表；
5. 精度与数值一致性报告；
6. 本文的执行后版本，将 `UNVERIFIED` 更新为实际验证状态；
7. 若没有候选过门禁，仍以 RT7 为最终版本，并完整交付“为何失败”的证据——不包装伪提升。

## 11. 最终优先级清单

**立即做：**`HC-CV00 → HC-CV01 → HC-CV02/03/04/05/06 → HC-CV07/08`。

**达到门槛再做：**`HC-CV09/10/11`；新 DOTPROD 或 aligned pruning 静态预测达标后才启动 `HC-CV12/13` 与 4 卡训练。

**最后做：**`HC-CV14 → HC-CV15`。

本轮最有希望形成“自研、可解释、可量化”贡献的不是简单换库或改线程，而是：**针对 D3000 两级共享缓存与 HALO 固定卷积 shape，设计 shape-specialized FP16 内核和流式 SGEMM 数据路径，并通过逐项消融证明每个改动究竟节省了多少时间。**

---

## 12. 执行后结果（2026-07-29 冻结）

### 12.1 路线完成情况

| 范围 | 实际结果 | 决策 |
|---|---|---|
| HC-CV00 | 从固定 NCNN commit 与 RT7 patch 干净重建；正确性、环境、父版本冻结 | KEEP_BASELINE |
| HC-CV01 | 精确 FP16 Exp：micro 1.267096×；100-tensor 网络节省 0.944046 ms、3/3 | KEEP |
| HC-CV02–04 | lane-FMA 全部回退；双输出 pack 复用晋级；HC-CV03/04 条件节省 0.980943/0.398955 ms | DROP lane；KEEP HC-CV03/04 |
| HC-CV05–06 | K2 早期条件收益仅 0.080412 ms；最终组合中转负；HC-CV06 作为阶段累计诊断保留 | DROP K2 in final；KEEP diagnostic chain |
| HC-CV07–11 | 流式 Pack-B、KleidiAI 整网接入、Winograd、完整阶段融合、预处理—首层融合均按门槛停止 | DROP / DROP_BY_GATE |
| HC-CV12 | DOTPROD oracle 触发四卡 QAT；mixed-QAT INT8 同精度节省 0.998356 ms、3/3；COCO 精度门禁通过 | KEEP |
| HC-CV13 | 四卡 control/light/medium/targeted 结构化剪枝全部完成；最佳剪枝仍未过精度门禁 | DROP_ALL_PRUNING_VARIANTS |
| HC-CV14 | 42 份 R1 报告 + K2 精确 leave-one-out R2；最终图级 `32.356471→29.348830 ms` | KEEP；K2 排除 |
| HC-CV15 | R1 45 次完整视频 + R2 20 次定向复测；两次审计和最终冻结审计通过 | KEEP_DEPLOYMENT / DROP_ATTRIBUTION |

所有有效负结果均保留。`INVALID` 仅表示实现或基础设施阶段失败，不混入算法负结论。

### 12.2 最终冻结路线

- Runtime：`HC-CV01 + HC-CV03 + HC-CV04`。
- 排除：`HC-CV05 K2` 及所有软件预取、流式 Pack-B、KleidiAI 整网、Winograd、首层融合候选。
- Model：`HC-CV12 three-island mixed-QAT INT8`。
- 最终标签：`KEEP_DEPLOYMENT_WITH_ATTRIBUTION_CAUTION`。

### 12.3 统一完整视频主结果

| 指标 | Baseline | Final | 变化/加速 |
|---|---:|---:|---:|
| 加权网络推理均值 | 32.671074 ms | 29.857732 ms | -2.813342 ms；1.094225× |
| 加权完整管线均值 | 54.786045 ms | 51.997185 ms | -2.788860 ms；1.053635× |
| 加权完整管线 p95 | 67.307397 ms | 64.450639 ms | -2.856758 ms；1.044325× |

三个场景的推理和 p95 均下降，每场景 baseline→final 为 3/3 配对获胜，最低场景完整管线加速 1.044628×。所有源帧和输出帧完整。

### 12.4 精度结果

| 指标 | NCNN FP32 | Mixed INT8 | 差值 |
|---|---:|---:|---:|
| COCO val2017 mAP50–95 | 0.379838604 | 0.377211065 | -0.002627539 |
| COCO val2017 mAP50 | 0.538940318 | 0.535468176 | -0.003472143 |

精度门禁为 KEEP。不同精度完整 COCO 总耗时不用于速度归因；正式速度只来自同精度、同输入、同执行器的配对口径。

### 12.5 贡献归因的最终边界

- HC-CV03/04 正式视频加权贡献：`0.410782 ms`，稳定通过。
- HC-CV12 QAT/INT8 正式视频加权贡献：`0.425083 ms`，稳定通过。
- HC-CV01 Exp：河内 R1+R2 共 8/8 配对方向为正，另两场景共 6/6 为正；稳健描述估计为 `0.699685 ms`。但 `loo_no_exp` 在 R1、R2 均出现双峰慢运行，R2 推理 CV=`23.570245%`，超过固定 2% 门槛，故其算术均值不得作为正式稳定贡献。
- 上述三项描述合计 `1.535550 ms`；相对整条路线 `2.813342 ms` 的 `1.277792 ms` 只记为交互与残差，不任意分配。

严格复合归因门禁为 DROP，但这不推翻独立通过的主部署门禁。二者必须同时呈现。

### 12.6 实测规模与审计

- R1：45 次完整视频、64,485 帧。
- R2：20 次完整视频、29,460 帧。
- 合计：65 次、93,945 帧。
- R1 审计：PASS；R2 审计：PASS，0 个失败检查。
- 最终冻结审计：PASS；18 个主清单对象、HC-CV14 320 文件、HC-CV15 365 文件、R1 45 视频哈希、R2 20 视频哈希、三个归档全部核验。

### 12.7 最终交付位置

- 总索引：[HALO-Core_卷积优化证据/README.md](HALO-Core_卷积优化证据/README.md)
- 完整实验注册表：[registry.csv](HALO-Core_卷积优化证据/registry.csv)
- 执行日志：[执行日志.md](HALO-Core_卷积优化证据/执行日志.md)
- HC-CV15 正式结果：[HC-CV15/README.md](HALO-Core_卷积优化证据/HC-CV15/README.md)
- 统计与复现验证：[HC-CV15/VALIDATION.md](HALO-Core_卷积优化证据/HC-CV15/VALIDATION.md)
- 最终冻结主清单：[HC-CONV-FINAL-MANIFEST-R2.txt](HALO-Core_卷积优化证据/最终冻结/HC-CONV-FINAL-R2/HC-CONV-FINAL-MANIFEST-R2.txt)

最终主清单 SHA-256：`4f2420b4f83daf6fd93bbcb76f0841ee29a7efd7438fe79fd1bf9b3af620d0ce`。
