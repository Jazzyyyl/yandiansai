# HALO-Core 下一轮 48 小时优化详细计划（HC-CV16～HC-CV24）

## Material Passport

| 项目 | 固定内容 |
|---|---|
| 计划版本 | R1，2026-07-29 |
| 唯一主目标 | 在飞腾 D3000 上继续降低 HALO-Core 最终路线的真实推理耗时 |
| 当前正式父路线 | `HC-CV01 + HC-CV03 + HC-CV04 + HC-CV12 three-island mixed-QAT INT8` |
| 正式推理基线 | `29.857731682 ms/frame` |
| 正式完整链路基线 | `51.997185051 ms/frame` |
| 精度基线 | mAP50-95 `0.377211065`；mAP50 `0.535468176` |
| 本轮时间预算 | 48 小时 |
| 计算资源 | 飞腾 D3000 CPU 主机；4×GPU 训练主机（仅在量化连续性 QAT 条件触发时使用） |
| 本轮不做 | PPT、答辩稿、宣传材料；与 HALO-Core 无关的扩展；已证伪路线的原样重跑 |
| 核心纪律 | 当前最终图重新剖析后才改代码；单变量；统一测速；负结果也登记；论文收益不得替代 D3000 实测 |

---

## 0. 执行结论

### 0.1 下一轮应优化什么

下一轮不再泛化为“继续找一个更快的卷积内核”，而是集中打穿卷积周围的三个真实开销边界：

1. **INT8 岛边界**：当前 3 个 INT8 卷积仍在运行时执行 FP16→INT8 量化和 INT32→FP16 反量化；`conv11 → Swish → conv12` 之间还会再次量化。
2. **SiLU 独立落盘**：当前热点 SGEMM/专用汇编路径通常先写完整卷积输出，再由独立 Swish 层读、算、写；“图上融合”不等于“寄存器内尾处理”。
3. **Concat/Slice 物化复制**：当前 NCNN 的 Arm Concat/Slice 会分配输出并复制；最终图有 17 个 `Concat → 1×1 Conv` 直接对，可尝试在卷积 pack 阶段直接读取多个分段，取消中间 Concat 张量。

这三个方向都命中当前最终模型的确切拓扑，并且与已经失败的“整网换后端、强制 Winograd、全网 INT8、近似 SiLU、普通图融合”不同。

### 0.2 硬目标、冲刺目标和数学边界

| 目标 | 推理耗时 | 相对当前推理节省 | 推理增量加速 | 假设其他阶段不变时的完整链路 | 完整链路增量加速 |
|---|---:|---:|---:|---:|---:|
| H48 最低成功线 | `< 29.000 ms` | `> 0.857732 ms` | `> 1.02958×` | `< 51.139453 ms` | `> 1.01677×` |
| H48 冲刺线 | `< 28.500 ms` | `> 1.357732 ms` | `> 1.04764×` | `< 50.639453 ms` | `> 1.02681×` |
| 完整链路 50 ms 伸展线 | `< 27.860547 ms` | `> 1.997185 ms` | `> 1.07169×` | `< 50.000 ms` | `> 1.03994×` |

非推理阶段固定项当前为 `22.139453369 ms`。因此，完整链路进入 50 ms 需要推理再降 `1.997185051 ms`，即当前推理的 `6.6890%`。这不是单个小补丁应承诺的收益，而是多项有效优化叠加且交互良好时的伸展目标。

### 0.3 优先级

| 顺序 | 实验 | 结论性目的 | 优先级理由 |
|---:|---|---|---|
| 1 | HC-CV16 当前最终路线重剖析 | 把代理热点升级为当前最终路线热点 | 所有后续代码工作的硬门禁 |
| 2 | HC-CV18 INT8 边界融合 | 去除三层已知转换、反量化尾处理和重复量化 | 拓扑明确，已有转换全包 oracle，收益机制最清楚 |
| 3 | HC-CV19 真实 Conv+SiLU 尾处理 | 在自研 1×1 内核寄存器内完成精确 SiLU | 代码入口和输出存储点已知，正确性可强约束 |
| 4 | HC-CV20 分段 Concat→1×1 | 取消热点 Concat 中间张量的分配和复制 | 当前图有 17 个直接对，代理复制占比可观 |
| 5 | HC-CV17 上游差分/小补丁 | 用低成本确认新版 NCNN 与 3×3 pack1to8 改动 | 快速、独立，但不能算作自研贡献 |
| 6 | HC-CV21 Slice 视图 oracle | 只验证价值与所有权安全，不直接冒险上线 | 有潜在收益，但 NCNN Mat 生命周期风险高 |
| 7 | HC-CV22 尺度连续性 QAT | 仅在仍有显著量化边界残差时扩大整数岛 | 当前精度预算极小，必须条件触发 |
| 8 | HC-CV23 目标算子自动调优 | 只搜索已经证明有效的原语参数 | 避免在错误内核上扩大搜索空间 |
| 9 | HC-CV24 三因子归因与正式封板 | 给出主效应、交互项和最终完整视频结果 | 满足“每项优化必须量化”的硬要求 |

---

## 1. 研究问题与可证伪假设

### RQ1：当前最终混合 INT8 路线的时间究竟落在哪里？

**H16**：重新剖析后，卷积、Swish、Concat/Slice、量化/反量化四类至少有一类可稳定解释 `≥0.5 ms` 的当前推理时间。

- 若不成立：停止按代理 profile 排序，以当前 profile 的新前两名重新立项。
- 这里的“当前”必须同时包含最终模型、最终 NCNN 补丁、最终线程/亲和性/内存池和最终输入尺寸。

### RQ2：三层 INT8 的边界开销能否在不改变数值语义的情况下消除？

**H18**：把 Concat+Quantize、反量化+精确 SiLU，以及 `conv11` 的 FP16/INT8 双输出合入现有执行路径，可在网络级稳定节省 `≥0.15 ms`，并保持中间 INT8 字节或最终张量在预设等价门槛内。

### RQ3：自研 1×1 内核中的真实 SiLU 尾处理是否优于独立 Swish？

**H19**：对 HC-CV03/04 已命中的 FP16 1×1 形状，在累加器写回前执行与现有 Swish 运算顺序一致的 FP16 SiLU，可去掉一次完整输出读写，并在网络级稳定节省 `≥0.10 ms`。

### RQ4：Concat→1×1 能否通过分段读取取消中间张量？

**H20**：对当前 profile 中最热的直接对，卷积 pack-B/输入整理阶段直接按逻辑 K 维读取多个输入段，可在不改变 GEMM 顺序的情况下取消 Concat 物化；Top-3/Top-5 合计网络收益达到 `≥0.20 ms`。

### RQ5：更高风险路线何时值得启动？

- **H21**：只有当前最终路线中可安全处理的 Slice 合计自耗时 `≥0.15 ms`，才值得继续所有权感知视图设计。
- **H22**：只有 HC-CV18 后残留量化/重标定开销 `≥0.15 ms`，且理论上必须改尺度才能消除，才使用 4 卡做新一轮 QAT。
- **H23**：只有一个原语已经达到网络 KEEP 门槛，才对它做 D3000 实测驱动的小空间调优。

---

## 2. 当前基线与瓶颈证据

### 2.1 唯一正式部署基线

| 指标 | 基线 | 当前最终路线 | 改善 |
|---|---:|---:|---:|
| inference mean | `32.671073622 ms` | `29.857731682 ms` | `2.813341940 ms`，`1.094224905×` |
| complete mean | `54.786044871 ms` | `51.997185051 ms` | `1.053634823×` |
| complete p95 | `67.307396984 ms` | `64.450638823 ms` | `1.044324745×` |
| mAP50-95 | `0.379838604` | `0.377211065` | `-0.002627539` |
| mAP50 | `0.538940318` | `0.535468176` | `-0.003472143` |

正式完整视频三场景均加速，且每场景 3/3 重启获胜。下一轮所有正式结论继续使用同一模型输入、视频集合、阶段边界和进程重启协议。

### 2.2 完整链路中还能改善什么

| 阶段 | 当前 mean | 完整链路占比 | 本轮处理 |
|---|---:|---:|---|
| inference | `29.857731682 ms` | `57.421823%` | 是，唯一主攻 |
| read + preprocess | `11.469388497 ms` | `22.057710%` | 本轮冻结 |
| encode | `9.781740926 ms` | `18.812059%` | 本轮冻结 |
| decode | `0.861673427 ms` | `1.657154%` | 本轮冻结 |
| draw | `0.021395310 ms` | `0.041147%` | 忽略 |
| NMS | `0.005255209 ms` | `0.010107%` | 忽略 |

由于不同场景的 I/O 与编码差异很大，**本轮自研算子收益先以固定 100 张量网络口径归因，再用三场景完整视频证明部署收益**。两者不得互相替代。

### 2.3 现有算子 profile 只能作为“代理先验”

现有 profile 是“最终 HALO 模型 + 基础 NCNN 插桩构建”，不是“HC-CV01/03/04/12 最终混合 INT8 运行时”。其网络均值为 `32.8258 ms`，主要构成为：

| 类别 | 代理耗时 | 代理网络占比 |
|---|---:|---:|
| Convolution | `21.795375 ms` | `66.3979%` |
| Swish | `4.327677 ms` | `13.1839%` |
| Concat | `2.184280 ms` | `6.6542%` |
| Slice | `0.645187 ms` | `1.9655%` |
| 未剖析残差 | `3.636279 ms` | `11.0764%` |

卷积分支中 SGEMM 为 `11.927517 ms`，W63 为 `4.713337 ms`，direct-3×3-s2 pack8 为 `2.211799 ms`，direct-3×3-s2 pack1to8 为 `0.976125 ms`。这些数值只用于决定 HC-CV16 应重点插桩什么，**不得直接作为当前路线收益上限或最终占比**。

代理卷积按输出分辨率分解后，80×80 是第一大头：

| 输出分辨率 | 代理卷积耗时 | 卷积内部占比 |
|---|---:|---:|
| 80×80 | `7.866603 ms` | `36.093%` |
| 160×160 | `4.588244 ms` | `21.052%` |
| 40×40 | `4.043581 ms` | `18.553%` |
| 20×20 | `2.634663 ms` | `12.088%` |
| 640×640 | `1.434067 ms` | `6.580%` |
| 320×320 | `1.228216 ms` | `5.635%` |

这也是 HC-CV18 优先于“继续随机挑层 INT8”的原因：当前三个有效 INT8 层的输入/相邻图集中在 80×80 热区（conv12 为 80→40 的 stride-2），且已有转换全包证据；但最终占比仍须 HC-CV16 复核。

### 2.4 当前最终图的可操作结构

- 82 个 Convolution、7 个 depthwise Convolution、77 个 Swish、23 个 Concat、10 个 Slice、29 个 Split。
- 77 个 `Conv/DWConv → Swish` 均为直接单消费者，图结构上具备融合条件。
- 17 个 Concat 直接进入 1×1 Convolution；其中 `cat1→conv11`、`cat10→conv44` 进入当前 INT8 岛。
- 10 个 Slice 中 9 个是强 channel-view 候选；`split1` 进入 Permute/MatMul 等多分支，是特殊情况，第一轮明确排除。
- 当前 INT8 三层为：
  - `conv11`：1×1，80×80，96→128；
  - `conv12`：3×3 s2，80×80，128→128；
  - `conv44`：1×1，80×80，256→64。
- `cat1→conv11→Swish` 后一支保留 FP16 skip，另一支进入 `conv12`；因此 `conv11` 适合“一次精确 SiLU、同时产生 FP16 skip 与 conv12 所需 INT8 输入”。

### 2.5 已知的 INT8 转换预算

HC-CV12 的转换全包 oracle 已测得：

| 形状 | FP16→INT8 quantize | INT8 全包相对 FP16 的净节省 |
|---|---:|---:|
| 1×1，80²，256→64 | `0.115286 ms` | `0.105068 ms` |
| 1×1，80²，96→128 | `0.027946 ms` | `0.110252 ms` |
| 3×3 s2，80²，128→128 | `0.052509 ms` | `0.391699 ms` |
| 合计 | `0.195741 ms` | `0.607019 ms` |

`0.195741 ms` 是三个输入量化阶段的已知目标预算，不代表能 100% 转化为网络净收益；反量化、独立 Swish、分配与缓存交互必须由 HC-CV16 补测。

当前三层 param 的 `int8_scale_term` 为 `2`，因此 NCNN 20240410 的 `use_int8_requantize = int8_scale_term > 100` 条件不成立：非 INT8 输入先进入 `quantize_to_int8`，卷积 int32 输出随后走 `dequantize_from_int32` 回到浮点存储，再执行独立 Swish。这使“相同尺度、相同舍入、只消除边界物化”成为可精确验证的首选路线，而不是先训练一个新模型。

---

## 3. 广泛调研结论及其适用边界

### 3.1 调研方法

- 检索日期：2026-07-29。
- 纳入：同行评审论文、官方源代码、官方发布说明、官方硬件/性能文档。
- 排除：无可复现实验的博客、只报 GPU 结果的方法、无法核对来源的“倍数提升”、与 D3000 指令集不兼容的 SVE/SME2/I8MM 路线，以及未引入新变量的已失败路线。
- 迁移原则：文献只用于解释“为什么该机制可能有效”和“如何设计实验”；所有速度结论必须回到 D3000 的当前最终路线实测。

### 3.2 一手证据矩阵

| 证据 | 可用机制 | 对本项目的直接含义 | 不可直接迁移的部分 |
|---|---|---|---|
| [NCNN 20240410 Concat Arm 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/concat_arm.cpp) / [Slice Arm 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/slice_arm.cpp) | 分配新输出并复制 | Concat/Slice 物化确实存在，不是推测 | 仍需当前模型逐层计时才能知道价值 |
| [NCNN 20240410 INT8 Convolution Arm 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/convolution_arm.cpp) | 非 INT8 输入会先量化；int32 输出再反量化/激活 | 精确定位 HC-CV18 的转换边界 | 代码行为不等于这些边界在 D3000 上的耗时 |
| [NCNN FP16 Convolution 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/convolution_arm_asimdhp.cpp) / [Swish 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/swish_arm_asimdhp.cpp) | 部分 SGEMM/专用路径计算完再独立执行 activation；Swish 会重新读写 | 需要“物理尾处理”，不能只改图参数 | 每个内核分支是否命中必须插桩确认 |
| [XNNPACK 官方仓库](https://github.com/google/XNNPACK) | NHWC、channel stride、零成本 Channel Split/Concat | 证明通过布局/视图消除通道复制是成熟方向 | NCNN pack8/NCHW 和 Mat 所有权不同，不能照搬 API |
| [DNNFusion](https://arxiv.org/abs/2108.13342) | 算子分类、图重写、候选融合与轻量 profiling | 先按依赖/访存模式生成候选，再在目标机筛选 | 论文硬件与模型收益不能外推到 D3000 |
| [HAWQ-V3](https://proceedings.mlr.press/v139/yao21a.html) | 端到端整数图，显式重视隐藏 float/int 转换 | HC-CV18/22 必须把边界转换计入真实延迟 | 其整数推理框架与 NCNN 实现不同 |
| [HAQ](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_HAQ_Hardware-Aware_Automated_Quantization_With_Mixed_Precision_CVPR_2019_paper.html) | 使用目标硬件延迟反馈，而不是只看 FLOPs/模型大小 | 混合精度层选择必须由 D3000 全包耗时决定 | 搜索算法本身未必值得在 48 小时内复现 |
| [TFLite INT8 量化规范](https://android.googlesource.com/platform/external/tensorflow/+/6b511124eb0fd1fdee83d25be9b5a1d10a31abe0/tensorflow/lite/g3doc/performance/quantization_spec.md) | Concat 等操作要求输入/输出共享量化参数 | 为 HC-CV22 的尺度对齐提供设计约束 | 这是 TFLite 规范，不是 NCNN 的强制条件 |
| [oneDNN Post-ops](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_post_ops.html) | 把 eltwise 等后处理并入主算子以降低内存压力 | 支持真实 epilogue 的机制判断 | 主要是 x86/oneDNN 实现，不能引用其性能数字 |
| [KleidiAI 官方仓库](https://github.com/ARM-software/kleidiai) | Arm 微内核与调度/融合调用方解耦 | 可借鉴小内核接口与融合边界 | 本项目完整后端接入已失败，不重跑整套集成 |
| [TVM](https://arxiv.org/abs/1802.04799)、[Ansor](https://www.usenix.org/conference/osdi20/presentation/zheng)、[TensorIR](https://arxiv.org/abs/2207.04296)、[Halide Auto-scheduler](https://halide-lang.org/papers/autoscheduler2019.html) | 目标硬件驱动的调度搜索与成本模型 | HC-CV23 只对已证明有效的原语做小空间实测搜索 | 不在 48 小时内迁移完整编译栈，也不引用论文加速比 |
| [Arm 性能分析概念](https://learn.arm.com/learning-paths/servers-and-cloud-computing/profiling-for-neoverse/performance-analysis-concepts/) / [Linux arm64 perf](https://www.kernel.org/doc/html/v6.2/arm64/perf.html) | cycles、instructions、cache/branch 事件辅助判定算力或带宽瓶颈 | HC-CV16 给 wall-time 增加机制证据 | PMU 事件可用性依内核与权限而变，wall-time 仍是最终判定 |
| [Google Benchmark 指南](https://github.com/google/benchmark/blob/main/docs/user_guide.md) | warm-up、重复、随机交错、统计稳定性 | 固化微基准重复与进程重启 | 不替代正式视频链路 |
| [NIST 2^k 全因子设计](https://www.itl.nist.gov/div898/handbook/pri/section3/pri333.htm) | 测全组合以识别主效应与交互 | HC-CV24 不再简单相加单项收益 | 张量因子效应不能自动当成完整视频效应 |

### 3.3 综合判断

1. **融合的价值来自取消张量落盘、复制或格式转换，不来自“少显示一个图节点”**。
2. **混合 INT8 的关键不是再找更多表面上快的层，而是缩小量化边界税**；否则算子级收益会被转换吃掉。
3. **Concat→1×1 比通用零拷贝 Slice 更适合先做**：前者可把多个输入保持在父张量生命周期内并直接喂卷积；后者如果直接返回非拥有视图，可能产生悬空指针或错误释放。
4. **自动调优只能在已验证的内核上做**。在 48 小时内复现完整 Ansor/TVM 搜索体系的工程成本大于可验证收益。
5. **新版 NCNN 只能作为部署底座候选**。上游改动的收益可使用，但不能包装为自研优化贡献；若更换底座，所有自研项必须在同一新底座上重测。

---

## 4. 机会预算与路线排序

### 4.1 预算不是收益承诺

| 机会 | 当前可见预算 | 本轮可接受目标 | 关键不确定性 |
|---|---:|---:|---|
| 三层输入量化 | 已知 `0.195741 ms` | HC-CV18 网络净省 `0.15–0.40 ms` | 融合后 pack、缓存和双输出成本 |
| INT8 反量化 + 3 个独立 Swish | HC-CV16 待测 | 包含在 HC-CV18 目标内 | 当前执行分支和数值顺序 |
| FP16 独立 Swish | 代理总计 `4.327677 ms` | HC-CV19 只以命中层实测预算定门槛 | 最终路线实际命中层数与 epilogue 开销 |
| Concat | 代理总计 `2.184280 ms` | Top-3/5 净省 `≥0.20 ms` | 热点集中度、分段读取额外寻址 |
| Slice | 代理总计 `0.645187 ms` | 仅当安全候选 `≥0.15 ms` 才实现 | Mat 所有权与多消费者生命周期 |
| 3×3 pack1to8 | 代理分支 `0.976125 ms` | 上游小补丁网络净省 `≥0.05 ms` | 最终混合 INT8 图可能已绕过部分分支 |
| 原语调优 | 只取已 KEEP 原语的自耗时 | 再取原语 `3–8%` 或网络 `≥0.05 ms` | 搜索噪声与输入过拟合 |

作为敏感性分析，代理 profile 中 Concat+Slice 合计 `2.829467 ms`。若在当前完整链路的其他部分完全不变、且能分别捕获该代理预算的 25%/50%/75%，对应的**假设性**网络节省为 `0.707367/1.414734/2.122100 ms`，完整链路增量加速约为 `1.0138×/1.0280×/1.0425×`。这张表只说明数据移动值得验证；代理构建、当前最终图和融合交互不同，因此它不是收益预测。

### 4.2 风险调整后的执行顺序

| 路线 | 潜在影响 | 当前证据强度 | 实现风险 | 48h 价值 |
|---|---|---|---|---|
| INT8 边界融合 | 中高 | 高 | 中 | **最高** |
| 自研 1×1 精确 SiLU epilogue | 中 | 高 | 中低 | **很高** |
| 分段 Concat→1×1 | 高 | 中高 | 中 | **很高** |
| NCNN 上游差分/小补丁 | 低到中 | 中 | 低 | 高（快速筛选） |
| Slice 所有权感知视图 | 中 | 中 | 高 | 条件性 |
| 尺度连续性 QAT | 中 | 中 | 高，且有精度风险 | 条件性 |
| 目标原语自动调优 | 低到中 | 依赖前序 | 中 | 收尾用 |

---

## 5. 实验依赖与代码隔离

```mermaid
flowchart LR
    A["冻结当前最终父路线"] --> B["HC-CV16 当前路线重剖析"]
    B --> C["HC-CV18 INT8 边界融合"]
    B --> D["HC-CV19 真实 SiLU epilogue"]
    B --> E["HC-CV20 分段 Concat→1×1"]
    B --> F["HC-CV17 上游差分"]
    B --> G["HC-CV21 Slice oracle"]
    C --> H{"残留边界开销 ≥0.15 ms?"}
    H -- 是 --> I["HC-CV22 四卡尺度连续性 QAT"]
    H -- 否 --> J["不训练"]
    C --> K["HC-CV23 仅调优 KEEP 原语"]
    D --> K
    E --> K
    F --> L{"更换底座?"}
    L -- 是 --> M["所有自研项同底座重测"]
    L -- 否 --> N["保持 20240410 父底座"]
    K --> O["HC-CV24 2^3 归因与正式视频"]
    I --> O
    G --> O
    M --> O
    N --> O
```

隔离原则：

- 每个实验从冻结父提交/补丁创建独立工作目录和构建目录，不覆盖正式二进制。
- 每个子项只有一个 `only_change`；组合项另建 ID，不回写单项结果。
- profile 构建与 release 构建分离；带计时器/ASan 的二进制不得进入正式速度表。
- CPU 正式 benchmark 时禁止在飞腾主机并发编译、压缩、校准或其他 benchmark。
- GPU 训练可以和飞腾 CPU 开发并行，但不能把 GPU 时间或 GPU 精度推断当作 CPU 速度结论。

---

## 6. HC-CV16：当前最终路线重剖析（硬门禁）

### 6.1 唯一变化

只增加观测，不改变模型、算子算法、线程数、亲和性、内存池、输入或输出。

### 6.2 固定输入

- 最终 `HC-CV01 + HC-CV03 + HC-CV04` NCNN 运行时。
- `HC-CV12 three-island mixed-QAT INT8` 的冻结 param/bin。
- 固定 100 张量及其顺序。
- 与 HC-CV15 相同的编译器、release flags、线程/绑核、预热和进程重启条件。

### 6.3 插桩层次

1. **网络分层计时**：Conv、DWConv、Swish、Concat、Slice、Split、其他。
2. **关键节点计时**：77 对 Conv→Swish、23 个 Concat、10 个 Slice，特别标记 cat1/conv11/conv12/cat10/conv44。
3. **INT8 边界计时**：
   - input quantize；
   - int8 pack/conv；
   - int32→FP16 dequant；
   - Swish；
   - 中间分配/复制。
4. **卷积分支命中计数**：HC-CV03 N4、HC-CV04 N6、SGEMM、W63、direct3×3s2、fallback。
5. **PMU 旁证**：若内核开放，记录 cycles、instructions、cache references/misses、branch misses；若不可用，登记 `PMU_UNAVAILABLE`，继续用 source timer 与 wall-time，不停工等待。

### 6.4 执行入口与产物

建议在飞腾主机固定：

```bash
cd /home/thtf/phytium_vision_turbo
bash tmp/conv_exec/HC-CV16/HC-CV16-LAUNCH-R1.sh
```

必须产出：

```text
HALO-Core_卷积优化证据/HC-CV16/
├── README.md
├── HC-CV16-MANIFEST-R1.json
├── HC-CV16-CURRENT-OP-PROFILE-R1.csv
├── HC-CV16-INT8-BOUNDARY-R1.csv
├── HC-CV16-BRANCH-HITS-R1.csv
├── HC-CV16-PMU-R1.json
├── HC-CV16-TENSOR-CHECK-R1.json
├── build_flags.txt
├── environment.txt
└── sha256sum.txt
```

### 6.5 通过门槛

- profile 构建输出与未插桩父路线逐元素一致。
- 分层 exclusive time + 已知框架开销能解释网络 wall-time 的 `≥90%`。
- 同一节点 5 次进程重启的排序稳定；Top-10 中至少 8 个位置不跨越两个以上名次。
- INT8 三层每次推理均命中预期分支，不允许 silent fallback。
- HC-CV18/19/20 的真实目标预算必须使用本实验数值更新；若排名翻转，按新证据调整顺序。

---

## 7. HC-CV17：NCNN 上游差分与隔离回移

### 7.1 目的

低成本回答两个问题：

1. 官方 [NCNN 20260526](https://github.com/Tencent/ncnn/releases/tag/20260526) 在相同模型/选项下是否整体更快；
2. [20240820 版本](https://github.com/Tencent/ncnn/releases/tag/20240820) 中 Arm `convolution_3x3_pack1to8_fp16s` 的 ldr/str 调整是否能单独改善当前命中分支。

### 7.2 子实验

| ID | 父项 | 唯一变化 | 归因标签 |
|---|---|---|---|
| HC-CV17-A | 当前 20240410 正式底座 | 完整升级到 20260526，其他不变 | `UPSTREAM_BUNDLE`，不可称自研 |
| HC-CV17-B | 当前 20240410 正式底座 | 只回移 3×3 pack1to8 ldr/str 相关补丁 | `UPSTREAM_ISOLATED` |

### 7.3 决策

- HC-CV17-B：100 张量网络净省 `≥0.05 ms`、5 次重启 4/5 获胜、输出 bit-identical 才 KEEP。
- HC-CV17-A：若净省 `≥0.30 ms` 且正确性完全通过，可成为**新部署底座候选**；但 HC-CV18/19/20 的贡献必须在同一新底座重新配对，不能把跨底座差值算成自研收益。
- 完整升级若引入输出、API、内存或线程行为变化，48 小时内优先保持旧底座，只回移经过隔离验证的小补丁。

---

## 8. HC-CV18：INT8 边界融合

### 8.1 当前路径与目标路径

当前关键路径：

```text
cat1(FP16 materialize)
  → quantize
  → conv11(INT8/int32)
  → dequant(FP16)
  → Swish(FP16 read/write)
  ├→ FP16 skip
  └→ quantize → conv12(INT8/int32) → dequant → Swish

cat10(FP16 materialize)
  → quantize → conv44(INT8/int32) → dequant → Swish
```

目标路径：

```text
cat1 inputs
  → segmented Concat+Quantize directly into conv11 INT8 packed input
  → conv11
  → fused dequant + exact FP16 SiLU once
  ├→ FP16 skip
  └→ quantized sibling directly consumed by conv12
  → conv12 → fused dequant + exact FP16 SiLU

cat10 inputs
  → segmented Concat+Quantize directly into conv44 INT8 packed input
  → conv44 → fused dequant + exact FP16 SiLU
```

### 8.2 子实验与单变量

| ID | 唯一变化 | 预期取消项 |
|---|---|---|
| HC-CV18-A | cat1/cat10 的 Concat+Quantize 合并为分段量化 pack | 两个 FP16 Concat 中间张量及随后读取 |
| HC-CV18-B | conv11 dequant+精确 SiLU 后同时生成 FP16 skip 与 conv12 INT8 输入 | 独立 Swish 全张量读写、conv12 前再次读取量化 |
| HC-CV18-C | conv12/conv44 的 dequant+精确 SiLU epilogue | 两个独立 Swish 层读写 |
| HC-CV18-ABC | 只组合已经单项通过的 A/B/C | 完整边界融合 |

### 8.3 数值等价要求

- 沿用当前冻结尺度、zero-point、舍入和饱和规则；A/B/C 首轮禁止改 QAT 权重或尺度。
- `conv11` 的 SiLU 只计算一次，但必须复现当前顺序：先得到当前等价 FP16 值，再执行与独立 Swish 相同的 FP16 运算，再量化供 conv12 使用。
- 目标不是复用可能改变舍入的 `v * sigmoid(v)` 表达式，而是实现当前 Swish 的“numerical twin”；以现有 [Swish Arm FP16 源码](https://raw.githubusercontent.com/Tencent/ncnn/20240410/src/layer/arm/swish_arm_asimdhp.cpp) 的操作顺序为准。
- 结构性复制消除应做到输出 bit-identical；若 epilogue 因编译器/指令顺序不能 bit-identical，必须满足：
  - 100 张量网络原始输出 `max_abs ≤ 9.77e-4`；
  - cosine similarity `≥ 0.99999999`；
  - 检测后处理输出一致性通过；
  - 再进入完整 COCO 增量精度门禁。

### 8.4 性能门槛与止损

- 单边界微基准：目标段 `≥1.08×` 或绝对省 `≥0.05 ms`；5 次重启至少 4/5 获胜，CV `≤2%`。
- 网络门槛：100 张量 mean 净省 `≥0.15 ms`，中位数加速 `≥1.005×`，3/3 独立重启获胜。
- 若某子项使转换减少但网络变慢，记录 cache/额外 pack/双输出开销后 DROP，不用算子局部数字覆盖网络结果。
- 两种实现仍不能稳定省 `0.05 ms` 的子项立即停止；继续推进其余子项。

### 8.5 证据

每个 A/B/C/ABC 独立保存：补丁、命中次数、边界分项、100 张量 AB/BA 原始 CSV、张量对比、二进制/模型哈希、结论。ABC 的差值不能倒灌为 A/B/C 单项收益。

---

## 9. HC-CV19：HC-CV03/04 真实精确 SiLU epilogue

### 9.1 新变量是什么

过去失败的是 NCNN 通用 `activation_type=7`、FastSiLU LUT 或 HardSwish；这些都没有证明 HC-CV03/04 自研内核在累加器写回前执行精确 SiLU 的效果。

本实验只改 HC-CV03 N4 / HC-CV04 N6 自研 1×1 内核的最终 store：

```text
FP16 accumulator
  → exact current-order SiLU
  → vst1q_f16 once
```

不再执行：

```text
store Conv output → reload in Swish → calculate → store again
```

### 9.2 适用形状

先由 HC-CV16 核对最终路线仍命中的 FP16 形状。已知候选集合为：

```text
160² 32→32
160² 48→64
80²  64→64
80²  80→80
40²  192→128
```

`80² 96→128` 与 `80² 256→64` 已进入 HC-CV12 INT8 岛，归 HC-CV18，避免重复计账。

### 9.3 实现顺序

1. 只为 custom kernel 增加 `activation_type==7` 分派，通用路径不动。
2. 在每个 `acc0[n]/acc1[n]` 写回前使用与当前独立 Swish 相同的 FP16 除法/exp 顺序。
3. 先保留图上的 Swish，以 debug 输出对比 custom epilogue 与独立层的张量。
4. 通过后为命中节点移除独立 Swish；未命中/不支持形状继续走原图。
5. 用 branch-hit 计数证明所有预期节点均命中，不接受静默 fallback。

### 9.4 门槛

- 纯数学 numerical-twin 首先追求逐元素 bit-identical。
- 若不能 bit-identical，沿用 HC-CV18 的严格张量门槛并触发完整 COCO。
- 被融合 Swish 的总实测预算必须先由 HC-CV16 给出；若预算 `<0.15 ms`，只保留实现样例，不进入 48 小时主线。
- 网络净省 `≥0.10 ms`、3/3 重启获胜、p95 不回退才 KEEP。
- 若 exp 导致寄存器压力、spill 或降低卷积吞吐，使净收益不足，按每个形状分别 KEEP/DROP，不强制整组开启。

---

## 10. HC-CV20：分段 Concat→1×1 Conv

### 10.1 核心设计

不是返回一个危险的零拷贝 Mat，也不是把输出头拆成多个输出。做法是让下游 1×1 Convolution 接收多个仍由原图持有的输入段：

- SGEMM 路径：pack-B 本就要把输入整理到内部布局；改成按累计 K 偏移从多个段读取，生成与原 Concat 完全相同的逻辑矩阵。
- HC-CV03/04 direct 1×1 路径：传入多个数据指针和段边界，在 K 循环跨段时切换源指针。
- cat1/cat10 的 INT8 版本归 HC-CV18-A；HC-CV20 中排除，避免双重贡献。

### 10.2 分层推进

| 阶段 | 内容 | 晋级条件 |
|---|---|---|
| S0 | 人工两段/三段微基准，验证逻辑 K 拼接与 pack 一致 | bit-identical；目标段省 `≥0.05 ms` |
| S1 | 当前 profile 最热 Top-3 `Concat→1×1` | 网络省 `≥0.12 ms`，3/3 获胜 |
| S2 | 扩至 Top-5 或所有实测有价值直接对 | 相对 S1 额外省 `≥0.08 ms`；否则停在 S1 |
| S3 | 只组合 HC-CV18/19 | 进入 HC-CV24，不在本项宣称组合收益 |

### 10.3 正确性与工程限制

- pack 后的字节序列应与“先 Concat、再原 pack”完全相同；卷积数学顺序不得改变。
- 不创建逃逸的 non-owning Mat view；多个输入的拥有者由当前 layer 调用期间保持存活。
- 每个候选记录输入段数、K 范围、pack 对齐、elempack、实际 Concat 自耗时、融合后新增 pack 成本。
- 第一版只支持 HC-CV16 证明最热且对齐明确的 channel-axis FP16 1×1；其他轴、动态形状、非 1×1 和特殊分支直接 fallback。

### 10.4 门槛与止损

- Top-3/5 网络净省目标 `≥0.20 ms`，但只有当它们在 HC-CV16 中的可取消总预算 `≥0.30 ms` 才开工。
- 5 次重启至少 4/5 获胜，candidate CV `≤1%`。
- 单个 pair 增加超过 100 行特例代码而净省 `<0.05 ms`，不继续扩展该 pair。
- 发现 pack 对齐导致额外复制等于或大于原 Concat 时 DROP。

---

## 11. HC-CV21：Slice 视图价值与生命周期 oracle

### 11.1 为什么不直接改成 `channel_range`

NCNN `Mat::channel_range` 能表达非拥有视图，但直接从 Slice 返回这种 view 可能不保留父 Mat 的 refcount；简单移动 data 指针又可能在最后一个别名释放时释放偏移地址。速度上的零拷贝不能以潜在悬空指针、重复释放或错误释放为代价。

### 11.2 本轮只做两件事

1. 用 HC-CV16 给 9 个普通 channel Slice 精确排序；特殊 `split1` 明确排除。
2. 做两个 oracle：
   - **consumer-fusion oracle（优先）**：不返回 view，让下游融合算子直接读取父输入的 channel 范围；
   - **ownership-aware view oracle（研究项）**：只有在可明确共享基址、refcount 和偏移释放语义时才实现原型。

### 11.3 安全门槛

- debug/ASan 构建通过重复构造、并行 extractor、多消费者、提前释放、异常退出和 1000 次循环。
- release 构建再测速；ASan 数值不可进入速度表。
- 原始输出 bit-identical。
- 只有安全候选总自耗时 `≥0.15 ms` 且网络净省 `≥0.10 ms` 才 KEEP。
- 任何所有权不确定、偶发错误或内存增长立即 DROP；48 小时内不扩大为通用 Mat ABI 修改。

---

## 12. HC-CV22：条件触发的四卡尺度连续性 QAT

### 12.1 触发条件

以下三项必须同时成立才启动训练：

1. HC-CV18 已通过但仍测得量化/重标定边界残差 `≥0.15 ms`；
2. 该残差不能用相同尺度、相同舍入的运行时融合消除；
3. 预计扩大整数连续区不会引入 D3000 不支持的算子或迫使更多慢层 INT8 化。

任一不成立，4 张卡保持空闲也不做无目的训练，把时间还给 CPU 主线。

### 12.2 四卡并行矩阵

YOLO11n 短 QAT 继续采用“一卡一候选”，避免 4 卡 DDP 通信占比过高：

| GPU | 变体 | 唯一变化 |
|---:|---|---|
| 0 | control-reproduce | 复现当前 HC-CV12 mixed-QAT，检验本轮训练环境漂移 |
| 1 | shared-scale-11-12 | 约束 conv11-SiLU 输出与 conv12 输入使用同一激活尺度 |
| 2 | continuous-island-11-12 | 调整 fake-quant 边界，使 conv11→SiLU→conv12 在训练图中显式连续 |
| 3 | concat-boundary-aligned | 只对 cat1/cat10 输入分支施加尺度对齐/量化感知约束 |

固定 seed、train/val 切片、5 epochs、batch、优化器、学习率和导出流程。四个候选不得同时改蒸馏、剪枝、输入尺寸或结构。

### 12.3 精度双门槛

当前路线相对 FP32 的 mAP50-95 只剩约 `0.0003725` 的全局预算，因此新数值路线必须同时满足：

- 相对当前最终路线：mAP50-95 `Δ ≥ -0.0003`，mAP50 `Δ ≥ -0.0005`；
- 相对原 FP32：mAP50-95 `Δ ≥ -0.0030`，mAP50 `Δ ≥ -0.0050`。

筛选顺序：小验证集排错 → 导出 → D3000 100 张量速度 → 只有速度和小验证均通过者才跑完整 COCO。GPU 训练结果本身不构成速度提升证据。

### 12.4 速度门槛

- 相对 HC-CV18 的相同运行时底座，100 张量净省 `≥0.15 ms`。
- 若只改变精度而 CPU 图上没有减少转换/重标定，直接 DROP。
- 四个候选全部失败后停止扩大 INT8 岛，不再尝试 full/protected INT8 的原样变体。

---

## 13. HC-CV23：只对赢家做 D3000 实测自动调优

### 13.1 搜索范围

最多选择两个已达到 KEEP 门槛的原语，不在全网盲搜。候选旋钮：

| 原语 | 可搜索参数 | 禁止项 |
|---|---|---|
| HC-CV19 epilogue 1×1 | N tile `{2,4,6,8}`、一次处理输出 pack `{1,2}`、K block 小集合 | 不重新尝试已失败的通用 lane-FMA/软件预取 |
| HC-CV20 segmented pack | spatial tile `{4,6,8}`、段切换策略、临时 buffer 复用 | 不恢复全量 BT 物化或已失败 streaming Pack-B 原样方案 |
| HC-CV18 INT8 boundary | quantize unroll `{2,4}`、融合 store pack、双输出 store 次序 | 不改变尺度/精度，不扩大 INT8 层 |

### 13.2 搜索协议

1. 静态生成有限候选，编译失败自动登记。
2. 微基准淘汰明显慢项；保留前 3。
3. 固定 100 张量网络以随机交错顺序复测前 3，每项 5 次独立进程。
4. 用未参与调优的正式三场景作为 holdout，只验证最终一项。

### 13.3 门槛

- 相对未调优 KEEP 实现，目标原语再快 `≥3%` 或网络再省 `≥0.05 ms`。
- 候选 CV `≤1%`，5 次至少 4/5 获胜。
- 若前 12 个有效编译候选没有一项网络省 `0.05 ms`，停止搜索。
- 调优收益独立登记为 HC-CV23，不与原语基础收益合并宣传。

---

## 14. HC-CV24：组合、全因子归因与正式封板

### 14.1 为什么不能继续简单相加

当前最终路线的已测部署总节省为 `2.813341940 ms`；稳定单项/描述性贡献相加后仍有约 `1.277791789 ms` 的残差/交互，占总节省约 `45.42%`。这说明内存层次、分支命中和图变换存在明显非加和性。

### 14.2 强制 2³ 张量全因子

选择本轮网络收益最大的三个独立赢家 A/B/C，构建全部 8 个组合：

```text
000, 100, 010, 001, 110, 101, 011, 111
```

- 每个组合固定 100 张量，5 个独立进程重启。
- 组合执行顺序按 restart 随机化并保存 seed，避免温度/时间漂移偏向某个组合。
- 计算 A/B/C 主效应、AB/AC/BC 两两交互和 ABC 三阶交互；同时报告 bootstrap 95% CI。
- 只有在 111 是最优稳定组合时才全部保留；若负交互吞噬某项贡献，保留更快子集。
- 因子效应标签为 `tensor_network_attribution`，不得伪装成完整视频分项贡献。

### 14.3 正式视频门禁

最低强制执行：

- 当前正式父路线 vs 最优最终组合；
- Hanoi、North、Slovenska 三个视频；
- 每场景 3 次独立进程；AB/BA 或随机配对顺序；
- 完整记录 inference、complete、p50/p95、read/preprocess、decode、NMS、draw、encode。

最终 KEEP 条件：

- inference mean 净省 `≥0.15 ms`；
- 三场景每个都为正，且每场景 3/3 paired wins；
- inference p95 不回退；
- complete mean 和 complete p95 都不回退；
- 无输出/检测漂移，或通过相应完整 COCO 门禁。

若 H48 剩余时间允许，再对最终组合做正式视频 leave-one-out。若时间不足，必须明确写：完整视频只证明整体部署收益，单项贡献来自 100 张量 2³ 设计；禁止补写虚构的完整视频分项。

### 14.4 精度复验规则

| 变更类型 | 要求 |
|---|---|
| 模型与网络输出 bit-identical 的纯运行时优化 | 保存 100 张量 hash/逐元素证明；可不重复完整 COCO |
| 输出不完全相同但在 numerical-twin 门槛内 | 完整 COCO，执行增量和全局双门槛 |
| HC-CV22 QAT/尺度变化 | 必须完整 COCO，不允许豁免 |

---

## 15. 统一测速口径

### 15.1 三层口径严格分开

| 层级 | 用途 | 主指标 | 能否作为正式部署结论 |
|---|---|---|---|
| 算子/边界微基准 | 判断机制与实现 | target segment mean/median、cycles、CV | 否 |
| 固定 100 张量网络 | 单项归因、全因子 | inference-only mean/median/p95 | 可作网络归因，不能替代视频 |
| 三场景完整视频 | 最终部署 | inference + complete mean/p95、paired wins | **是** |

历史 `94.054 ms` 等异口径数字不进入本轮主表；除非能同时证明模型、输入、阶段边界、线程、预热、计时区间和输出完全相同，否则只标记为 `LEGACY_NON_COMPARABLE`。本轮当前推理比较锚点唯一为 `29.857731682 ms`。

### 15.2 固定环境

- 同一 D3000 主机、相同 cluster/核心集合、线程数、OpenMP/NCNN affinity。
- 相同 governor、温度预热、内存池、lightmode、fp16 storage/arithmetic、packing、Vulkan 关闭状态。
- 相同模型 param/bin hash、输入张量 hash、编译器和链接库 hash。
- 每次正式 benchmark 前记录负载、频率、温度可见信息；发现后台负载则让该轮作废并登记，不删除原始行。

### 15.3 统计协议

- 微基准：充分 warm-up；每个候选至少 5 个独立进程；随机交错 A/B；报告 mean、median、p95、std、CV、wins。
- 100 张量网络：固定张量与顺序；父/候选相邻配对；至少 3 个独立进程，晋级项 5 个。
- 正式视频：每场景父/候选配对 3 次；报告逐场景，不只报聚合均值。
- 保留每一帧/每一张量原始 CSV；摘要 JSON 不得替代原始数据。
- 任何计时器插桩结果只用于占比；正式速度来自无插桩 release 构建。

### 15.4 通用速度门槛

| 门禁 | 最低条件 |
|---|---|
| 微基准晋级 | `≥1.08×` 或省 `≥0.05 ms`；4/5 wins；CV `≤2%` |
| 100 张量 KEEP | 省 `≥0.10 ms`；speedup `≥1.003×`；3/3 wins；CV `≤1%` |
| 正式视频 KEEP | 省 `≥0.15 ms`；三场景均正；每场景 3/3 wins；p95 与 complete 不回退 |
| H48 总体成功 | 最终 inference `<29.000 ms`，且精度/完整链路全部守门 |

子实验可使用更严格的专属门槛；不能放宽上述正式门槛。

---

## 16. 优化记录与贡献归因

### 16.1 每次实验必须写入 ledger

在 `HALO-Core_最终复现包/optimization_ledger_R3.csv` 增加以下字段：

```text
experiment_id
parent_id
timestamp_start
timestamp_end
research_question
hypothesis
only_change
code_commit
patch_sha256
model_param_sha256
model_bin_sha256
binary_sha256
input_sha256
compiler
build_flags
runtime_options
branch_hits
micro_parent_ms
micro_candidate_ms
tensor_parent_ms
tensor_candidate_ms
video_parent_ms
video_candidate_ms
speedup
absolute_save_ms
cv
paired_wins
tensor_equivalence
map50
map50_95
gate_result
decision
failure_reason
interaction_group
evidence_path
notes
```

### 16.2 强制决策标签

- `KEEP_DEPLOYMENT`：正式视频、正确性和精度均通过。
- `KEEP_COMPONENT`：单项网络通过，等待组合/视频。
- `KEEP_UPSTREAM`：可部署但非自研贡献。
- `DROP_SPEED`：正确但无稳定网络收益。
- `DROP_ACCURACY`：速度通过但精度失败。
- `DROP_CORRECTNESS`：张量/检测不等价。
- `DROP_COMPLEXITY`：收益不足以覆盖维护/ABI 风险。
- `CONDITIONAL_NOT_TRIGGERED`：前置量化条件未成立。
- `LEGACY_NON_COMPARABLE`：历史口径不一致。

### 16.3 贡献报告规则

1. 单项只报告“相对同一父项”的配对差值。
2. 升级 NCNN 的差值单独列为 upstream，不归入自研。
3. 最终总收益以完整视频父→最终差值为准。
4. A/B/C 的主效应和交互来自 2³ 网络实验；不得把单项均值简单相加。
5. 因舍入产生的负值、非加和残差和失败项全部保留，禁止只展示赢家。

---

## 17. 48 小时排程

| 时间 | 飞腾 CPU 主线 | 4×GPU 主线 | 决策点/交付 |
|---|---|---|---|
| H0–H1 | 冻结父路线、环境、模型/二进制/输入哈希；建 R3 ledger | 不训练 | 父路线可一键复现 |
| H1–H4 | HC-CV16 当前路线重剖析；更新真实 Top 表 | 不训练 | **硬门禁：重排 CV18/19/20** |
| H2–H7 | HC-CV17-A clean build、HC-CV17-B 隔离补丁；benchmark 严格串行 | 不训练 | 上游底座 KEEP/DROP |
| H4–H10 | HC-CV18-A Concat+Quantize | 不训练 | A 单项门禁 |
| H8–H16 | HC-CV18-B/C INT8 epilogue 与双输出；组合 ABC | 不训练 | CV18 KEEP/DROP；测残留边界 |
| H10–H20 | HC-CV19 numerical-twin、命中形状逐项开关 | 不训练 | 逐形状 KEEP/DROP |
| H16–H28 | HC-CV20 S0→Top-3→Top-5 | 若 CV22 三条件成立，H18 起准备数据/环境 | CV20 最小有效集合 |
| H24–H32 | HC-CV21 只做热点和生命周期 oracle；若 P0 延迟则让路 | 条件成立时 4 卡各跑一候选；否则空闲 | Slice 是否值得继续；QAT 候选初筛 |
| H30–H38 | HC-CV23 对最多两个赢家做有限实测搜索 | 最佳 QAT 导出/短验证；只给通过项做完整 COCO | 选定最终三个因子 |
| H38–H43 | HC-CV24 全 8 组合 × 5 restart 的 100 张量 2³ 实验 | 若需要，完成唯一最佳 QAT 的 COCO | 主效应/交互表，选最优组合 |
| H43–H47 | 当前父路线 vs 最优组合，三场景完整视频 3× 配对 | 停止训练 | 正式速度与完整链路结论 |
| H47–H48 | checksum、证据包、README、ledger、失败清单、恢复验证 | 下载并固化必要权重 | R1 封板，可审计交付 |

排程规则：

- 这是依赖驱动时间表，不是要求每条路线都做完。P0 未通过时，优先砍 HC-CV21/22/23，不挤占正式视频。
- 飞腾 benchmark 永远串行；可并行的是代码准备、GPU 训练和本地证据整理。
- H43 前必须冻结最终组合，H43 后不得临时加入未经分层门禁的新补丁。

---

## 18. 远程执行与资源规则

### 18.1 飞腾主机

```bash
ssh "${PHYTIUM_USER}@${PHYTIUM_HOST}"
cd /home/thtf/phytium_vision_turbo
```

- 不把密码写入脚本、计划、日志或 git。
- 生产 benchmark 前清空本项目遗留后台任务并核对当前进程；不终止不明系统/他人任务。
- 每个 `HC-CVxx-LAUNCH-R1.sh` 负责 preflight、build、correctness、speed、package，任何阶段失败即停止该候选后续门禁。

### 18.2 四卡训练主机

```bash
ssh -p "${TRAINING_SSH_PORT}" "${TRAINING_USER}@${TRAINING_HOST}"
```

- 只有 HC-CV22 条件触发才占用 4 卡。
- 默认四张卡分别承担一个候选；只有单个训练预计足够长且显存/通信收益明确时才考虑 DDP。
- 用 `CUDA_VISIBLE_DEVICES=0/1/2/3` 隔离候选，分别保存日志、checkpoint、环境和 seed。
- CPU 飞腾测速是唯一延迟真值；训练机不得替代。

---

## 19. 风险、反证和止损

### 19.1 最强反对意见

**当前热点排序来自代理构建，而不是最终混合 INT8 运行时，因此本计划的 CV18/19/20 顺序可能错误。**

应对：HC-CV16 是硬门禁。若当前最终 profile 显示转换、Swish 或 Concat 不再是大头，立刻按新 Top-2 改排程，不因已经写好计划而继续错误路线。

### 19.2 主要技术风险

| 风险 | 早期信号 | 处理 |
|---|---|---|
| 融合增加寄存器压力/溢出 | 目标内核 cycles 上升、spill、网络变慢 | 按形状关闭；不强制全开 |
| INT8 双输出抵消节省 | quant 少了但 store/pack 增多 | 分项计时；B 单项不达标即 DROP |
| Concat 分段读取寻址过重 | pack 阶段增长接近原 memcpy | 只保留段数少、K 大、热点明确的 pair |
| Slice view 生命周期错误 | ASan、随机崩溃、内存增长 | 立即 DROP；不改通用 ABI |
| QAT 烧掉剩余精度预算 | 小验证已低于增量门槛 | 不跑完整 COCO，停止该候选 |
| 新版 NCNN 改变多变量 | 输出/线程/内存行为变化 | 只保留隔离小补丁或放到赛后 |
| benchmark 温漂/系统噪声 | parent 也随时间单调漂移、CV 高 | 随机交错、重启、记录温度；异常轮不作结论 |
| 因子间负交互 | 111 慢于某个子组合 | 用 2³ 选最快子集，不坚持全组合 |

### 19.3 明确不重复的路线

- lane-FMA 原样方案；
- 通用软件预取；
- K2 最终路线；
- streaming Pack-B 原样方案；
- KleidiAI/ACL 整体后端替换；
- Winograd 强制/融合；
- direct3×3s2 整网替换；
- 结构化剪枝；
- full/protected INT8；
- 线程/亲和性/内存池/LTO/fast-math 的旧组合；
- 输出头 native separate outputs；
- HardSwish、FastSiLU LUT 或其他近似 SiLU。

只有引入清晰新变量、命中不同代码路径并建立新假设时，才允许引用旧路线的局部机制；不得换名重跑。

---

## 20. H48 必须交付

```text
HALO-Core_卷积优化证据/
├── HC-CV16/  # 当前最终 profile
├── HC-CV17/  # 上游差分
├── HC-CV18/  # INT8 边界融合
├── HC-CV19/  # 真实 SiLU epilogue
├── HC-CV20/  # segmented Concat→1×1
├── HC-CV21/  # Slice oracle
├── HC-CV22/  # 条件 QAT；未触发也有说明
├── HC-CV23/  # 目标调优
└── HC-CV24/  # 全因子、正式视频、封板

HALO-Core_最终复现包/
├── optimization_ledger_R3.csv
├── HC-CV24-FACTORIAL-R1.csv
├── HC-CV24-FORMAL-VIDEO-R1.csv
├── HC-CV24-FINAL-SUMMARY-R1.md
├── final_runtime.patch
├── final_model.param
├── final_model.bin
├── reproduce_final.sh
└── sha256sum.txt
```

每个实验目录最低包含：`README.md`、manifest、原始 CSV/JSON、环境、构建 flags、补丁、哈希、正确性、速度摘要、结论和失败原因。`CONDITIONAL_NOT_TRIGGERED` 也必须有 README，不能以空目录代替。

---

## 21. H48 决策表

| 结果 | 决策 |
|---|---|
| `<28.5 ms` 且所有门禁通过 | 冲刺成功；冻结为新正式路线，停止临时扩项 |
| `28.5–29.0 ms` 且门禁通过 | 本轮成功；冻结，再针对 HC-CV16 新剩余热点排下一轮 |
| `29.0–29.7 ms` 且有稳定单项 | 保留组件结果但不宣称达到本轮总目标；用交互表确定下一步 |
| `≥29.7 ms` 或三场景不稳定 | 不替换当前正式路线；保留全部负结果与机制证据 |
| 精度/正确性失败 | 无论速度多快均不部署 |

本轮最终报告必须同时回答：

1. 当前最终路线的真实 Top-10 耗时是什么；
2. 每项优化相对同父项节省多少，置信度和 wins 如何；
3. 三项主要赢家的交互是正还是负；
4. 最终三场景 inference/complete/p95 是否全部改善；
5. 精度为什么可以豁免完整 COCO，或完整 COCO 是否通过；
6. 哪些路线失败、失败在哪个门禁、为什么不再投入。

---

## 22. 结论

下一轮最有希望的突破不是继续堆叠泛用卷积技巧，而是把当前三个有效 INT8 岛和自研 FP16 1×1 内核真正接入“少落盘、少复制、少转换”的执行图。执行上必须先用 HC-CV16 把代理 profile 替换为当前最终路线证据，然后依次验证 HC-CV18、HC-CV19、HC-CV20；更高风险的 Slice、尺度 QAT 和自动调优全部条件触发。最终用 2³ 全因子网络实验量化主效应和交互，再以统一三场景完整视频决定是否替换正式路线。

这套方案的价值不只在于争取 `<29.0 ms`，还在于无论成功或失败，都能留下可复现、可比较、可归因的优化记录，避免再次出现“局部 benchmark 很快，但最终部署收益说不清”的情况。

---

## 23. 研究与 AI 使用披露

本计划使用 AI 辅助整理项目证据、检查图拓扑、检索一手资料、构建可证伪实验和审计指标。所有外部性能机制均回溯到论文、官方源码或官方文档；任何文献中的速度数字都不作为飞腾 D3000 结论。最终代码、张量等价、速度、精度和贡献值必须由上述本地/远程实验产物验证。

---

## 24. 实际执行结果与最终封板（2026-07-29）

本计划的 HC-CV16～HC-CV24 主线、正式视频、100 张量独立正确性检查和干净 commit 重建审计均已完成。最终选择为 `a0_b1_c1`，即 HC-CV19 精确 SiLU 卷积尾声（B）与 HC-CV18-A `cat10` 分段量化（C）；HC-CV18 边界融合（A）在最终组合上下文中回退，故剔除。

### 24.1 各轮决定

| 实验 | 最终决定 | 可计入贡献 | 核心证据 |
|---|---|---:|---|
| HC-CV16 | PROFILE_ONLY | 否 | 卷积 66.76%，其后为 Swish、Concat、Slice |
| HC-CV17-R2 | KEEP_UPSTREAM | 否（上游） | 28.967514→28.721300 ms，6/7，逐字节一致 |
| HC-CV18-R3 | 中间 KEEP，最终 DROP A | 否 | 旧上下文省 0.156086 ms；`A_given_B1_C1=-0.096580 ms` |
| HC-CV19-R3 | KEEP B | 是 | 8/9；截尾节省 0.384286 ms；逐字节一致 |
| HC-CV20-R1/R2 | DROP_STABILITY | 否 | 截尾潜力 0.870271 ms，但候选 CV=1.619% 仍未过 1.5% 门 |
| HC-CV18-A-R1 | KEEP C (`cat10`) | 是 | 7/7；截尾节省 0.710460 ms；逐字节一致 |
| HC-CV21-R1 | INVALID_INFRA | 否 | ASan 库名链接错误，无速度样本 |
| HC-CV21-R2/R3 | DROP_STABILITY | 否 | 正确且 ASan 通过，约 1 ms 潜力；两轮稳定性失败 |
| HC-CV18-B-R1 | INVALID_PROBE | 否 | FP16 type0 被错读为 FP32 |
| HC-CV18-B-R2 | INVALID_WRONG_OUTPUT | 否 | 15.5 ms 假提升来自测错输出，严格排除 |
| HC-CV18-B-R3 | DROP_SPEED | 否 | 精确零差，但 27.308200→27.390489 ms，仅 2/9 |
| HC-CV22 | CONDITIONAL_NOT_TRIGGERED | 否 | 三个训练触发条件仅 1 个成立；未提交四卡训练 |
| HC-CV23 | KEEP_BASELINE | 否 | 12 点实测中 t6_u1 仍最优，无调参收益 |
| HC-CV24 | KEEP_FINAL B+C | 是 | 2³、40 次测量，28.718060→27.396520 ms，5/5 |

### 24.2 全因子归因

HC-CV24 的全局 saving effects 为：A `-0.029125 ms`、B `0.506525 ms`、C `0.966795 ms`、AB `0.106475 ms`、AC `0.045305 ms`、BC `-0.058185 ms`、ABC `-0.219235 ms`。在最终采用的 A=0 平面，B 边际主效应 `0.400050 ms`，C 边际主效应 `0.921490 ms`，B+C 相对各自 standalone 多省 `0.322100 ms`；总对角节省 `1.321540 ms`。这些值来自同一二进制的全组合测量，不能与早期单轮收益直接相加。

### 24.3 统一正式视频口径

上一正式方法与新终版使用同一 mixed-INT8 模型权重、同硬件、同输入、同 640 尺寸、同 8 线程绑核、同预处理/后处理/绘制/编码。三场景×三配对重启共 18 个完整运行、25,794 个实测帧：

- 加权推理 `29.797706→28.568603 ms`，节省 `1.229103 ms`，加速 `1.043023×`；
- 加权完整管线 `51.866556→50.632394 ms`，加速 `1.024375×`；
- 加权完整管线 p95 `64.507325→63.101148 ms`；
- 每场景 3/3 获胜、每条路线 CV≤2%、所有帧完整、代表视频解码逐帧一致，十项门禁全部通过。

历史 `94.054 ms` 是 strict-FP32 model+tail，继续保留在旧实验账本，但不得与本轮 mixed-INT8 inference-only 或完整视频数字直接相减。

### 24.4 最终复现与记录状态

- 父版/终版独立执行器对 100 个真实张量生成的完整输出流 SHA-256 均为 `046a560cbd440e9b4526815c806aee7ad6c0be95b8eee9c3432d500580c76c45`；
- 从 NCNN base commit `56775de50990ab7f16627efdcf5529b49541206f` 干净重建，补丁逐字节一致、输出摘要复现，重建均值与参考差 `-1.9458%`，通过 ±5% 门；
- `optimization_ledger_R3.csv`、证据 registry、执行日志均记录有效、无效、条件未触发和失败轮次；
- 最终增量复现包包含图、权重、源码补丁、复现脚本、全因子表、正式视频报告、6 个代表输出视频及全文件 SHA-256 清单。

本轮封板后，下一轮只进入已经重新排序的 `NR-CV01～05`：优先扩展高分辨率精确 SiLU store fusion，其次重写 HC-CV20 的静态专用分段微核，再处理 Slice allocator/arena 稳定化；QAT、继续 tile 搜索和已证伪通用路线停止投入。
