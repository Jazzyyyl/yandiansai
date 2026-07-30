# HALO-Core HC-CV33–36：卷积热点迁移与输出驻留优化计划

## Material Passport

- 制定日期：`2026-07-29`
- 目标平台：Phytium D3000 EN8-C，8 核，2.5 GHz，AArch64 FP16/ASIMD
- 缓存约束：每核 `64 KiB L1D + 512 KiB L2`；每 4 核共享 `4 MiB L3`；8 核共享 `8 MiB L4`
- 冻结源码：NCNN `56775de50990ab7f16627efdcf5529b49541206f`
- 条件父版本：`HC-CV32-CONV1-FINAL-R1`，须由 `HC-CV32-FORMAL-VIDEO-R2` 最终门禁确认
- 目标：继续降低 HALO-Core 整网推理时间；不改变模型、精度、算术顺序或部署接口
- 记录原则：KEEP、DROP、INVALID 均独立留档；单项、交互项和组合净效应分开报告

## 0. 决策摘要

conv1 已不再是唯一首要矛盾。按当前层级画像，下一阶段应按以下顺序推进：

1. `conv_2`：先解决只有 4 个输出-pack 任务导致的 4/8 核利用率上限，再取消约 `6.289 MiB/帧` 的显式 padding 搬运。
2. `conv_2`：在最佳行分块上测试跨输入-pack 的 output-stationary 微内核，目标消除约 `6.250 MiB/帧` 的输出部分和往返流量。
3. `conv_7`：测试更小的 L2 行块与 no-pad。虽然它已有 8 个输出-pack 任务，但行块可以让同一输入 stripe 在 8 个输出 pack 间留在私有 L2。
4. `conv_7`：测试 output-stationary。该层有 8 个输入 pack，理论可消除约 `12.500 MiB/帧` 的输出部分和往返流量，是数据流优化的更高上限目标。
5. 只有 direct 路线连续止损，才进入 indirect-convolution/implicit-GEMM；不把 im2col 或通用库替换作为本轮首选。

本阶段不再把“更多 unroll”“盲目 prefetch”“全局线程亲和性”当主要变量。这些变量要么已有负证据，要么没有触及任务数、padding 与部分和回写三个结构性浪费。

## 1. 热点与算力特征

| 层 | 形状 | 标量 MAC | 当前参考耗时 | 关键限制 |
|---|---|---:|---:|---|
| `conv_2` | `320×320×16 → 160×160×32`, 3×3/s2 | `117,964,800` | 约 `1.4134 ms` | 仅 4 个 p-task；显式 padding；q 间回写 |
| `conv_7` | `160×160×64 → 80×80×64`, 3×3/s2 | `235,929,600` | 约 `1.3389 ms` | padding；8 次 q 部分和回写；输入重复读取 |

conv7 的 MAC 数约为 conv2 的 2 倍，但耗时相近，说明 conv2 的主要问题不是算术量，而是低输出通道数下的线程扩展与数据移动。这个差异使 conv2 成为验证“空间任务 + L2 slicing”的最佳对象。

层级 profile 只用于定位，不与 release 全网耗时直接相减。正式贡献必须来自同一轮、同一输入、同一二进制控制路径、交替顺序的 whole-model 配对测试。

## 2. 静态数据流预算

### 2.1 conv2

| 项目 | 计算 | 逻辑规模 |
|---|---|---:|
| 原输入 | `320×320×16×2 B` | `3.125 MiB` |
| padded 输入 | `322×322×16×2 B` | `3.164 MiB` |
| 显式 padding 最低读+写 | 原输入读 + padded 写 | `6.289 MiB` |
| 最终输出 | `160×160×32×2 B` | `1.5625 MiB` |
| 当前 bias + 2q 读写 | `1 write + 2×(read+write)` | `7.8125 MiB` |
| output-stationary 可消除 | 当前减最终单写 | `6.2500 MiB` |
| 权重 | `32×16×3×3×2 B` | `9 KiB` |

### 2.2 conv7

| 项目 | 计算 | 逻辑规模 |
|---|---|---:|
| 原输入 | `160×160×64×2 B` | `3.125 MiB` |
| padded 输入 | `162×162×64×2 B` | `3.203 MiB` |
| 显式 padding 最低读+写 | 原输入读 + padded 写 | `6.329 MiB` |
| 最终输出 | `80×80×64×2 B` | `0.78125 MiB` |
| 当前 bias + 8q 读写 | `1 write + 8×(read+write)` | `13.28125 MiB` |
| output-stationary 可消除 | 当前减最终单写 | `12.5000 MiB` |
| 权重 | `64×64×3×3×2 B` | `72 KiB` |

这些是由源码循环结构推导出的逻辑字节数，不冒充 DRAM/PMU 实测。正式实验需同时记录 wall time、层级时间与可用 PMU 事件，判断节省发生在指令、L1/L2 还是更低层级。

## 3. L2 行块设计

### 3.1 conv2 推荐扫描

单个输出 stripe 的保守工作集按“所需 padded 输入行 + 全部输出 pack 的 stripe + 全部权重”估算：

| 输出行块 H | 输入行 | 输入 | 输出 | 权重 | 合计 | 判定 |
|---:|---:|---:|---:|---:|---:|---|
| 8 | 17 | `175,168 B` | `81,920 B` | `9,216 B` | `266,304 B` | 充裕 |
| 10 | 21 | `216,384 B` | `102,400 B` | `9,216 B` | `328,000 B` | 首选 |
| 16 | 33 | `340,032 B` | `163,840 B` | `9,216 B` | `513,088 B` | 贴近 512 KiB，风险高 |
| 20 | 41 | `422,464 B` | `204,800 B` | `9,216 B` | `636,480 B` | 明显溢出 |

预注册扫描为 `H={8,10,16,20,32,40}`。H10 产生 16 个静态任务，恰好每核两个；H16 的理论工作集几乎占满 L2，容易受到代码、栈、关联度和其他数据干扰，因此不能只按容量等式选它。

### 3.2 conv7 推荐扫描

conv7 的全部权重为 72 KiB，行块必须更小：

- `H=5`：11 个输入行，输入 `228,096 B`；输出 `51,200 B`；权重 `73,728 B`；合计 `353,024 B`，约 `344.8 KiB`。
- `H=8`：17 个输入行，输入 `352,512 B`；输出 `81,920 B`；权重 `73,728 B`；合计 `508,160 B`，已接近 L2 上限。
- `H=10`：合计约 `611,584 B`，不应作为主候选。

因此 conv7 扫描 `H={4,5,8,10}`，预期 H5 最稳。这里的空间任务不是为了增加 8 核并行度，而是把循环改成 `stripe → p → q`，使一个输入 stripe 在多个 p 之间被私有 L2 复用。是否胜过原有 `p → q → full-spatial` 必须实测。

## 4. HC-CV33：conv2 行分块 × no-pad

### 4.1 因子定义

| 单元 | A：空间行块 | B：取消显式 padding | 用途 |
|---|---:|---:|---|
| `a0_b0` | 0 | 0 | 同二进制控制 |
| `a1_b0` | 最佳 H | 0 | 调度/L2 主效应 |
| `a0_b1` | 0 | 1 | no-pad 主效应 |
| `a1_b1` | 最佳 H | 1 | 组合与交互效应 |

### 4.2 实现约束

- 只命中 exact shape：`320×320×2 pack8 → 160×160×4 pack8`，3×3/s2，pad1，FP16，activation=0。
- 热区继续机械复用 NCNN 原 pack8 汇编，FMLA 次序不变。
- no-pad 仅对首行和首列调用独立零边界点内核；该偶数输入/s2 形状不会访问右、下 padding。
- 每个 stripe 独占完整输出行区间，无 false sharing 和跨任务部分和。
- 诊断 trace 必须证明 H10 时生成 16 个任务且覆盖 8 个 CPU；正式计时关闭 trace。
- 先扫 H，再冻结唯一 H 做 2×2 因子；不得在正式块内继续调参。

### 4.3 决策门槛

- 开发门：`conv_2` 输出、下一 blob 与 `out0` 全部 byte-exact。
- tile 诊断：3 个有效配对块中至少 2 胜，paired P95 中位不回退；按 paired mean saving 中位最大者选 H。
- 因子筛选：5 个有效块；`a1_b0 / a0_b1 / a1_b1` 分别过门。候选至少 4/5 胜、mean saving 中位 `≥0.10 ms`、P95 saving 中位 `≥0`，且各单元 CV `≤1.5%`；在过门单元中按 paired mean saving 中位最大者晋级。这样不会因另一因子的负交互丢弃真正有效的 standalone 优化。
- 筛选通过后仍需独立 9 重启 fixed100 正式复现，不能把 5 块 screen 直接登记为最终贡献。

## 5. HC-CV34：conv2 output-stationary q 融合

### 5.1 核心变化

当前数据流是：

```text
bias 写输出
  q0: 读输出 → 9×8 lane-FMLA → 写输出
  q1: 读输出 → 9×8 lane-FMLA → 写输出
```

候选数据流是：

```text
4 个空间输出向量从 bias 初始化到 v28-v31
  q0: 完成原顺序的 9×8 lane-FMLA
  q1: 完成原顺序的 9×8 lane-FMLA
最终一次写回 4 个输出向量
```

存回并重新载入 FP16 向量不会额外改变数值；只要 q、kernel-position 和 lane 的 FMLA 顺序完全一致，跨 q 保持寄存器可以做到 byte-exact。该判断必须由逐 blob 比较验证，不能只靠理论。

### 5.2 微内核设计

- 保留 4 个空间累加器，避免 HC-CV31 WR3 因 4→3 空间 ILP 降低导致的回退。
- 使用汇编内 q 循环，而不是复制两份 288-FMLA 代码，控制指令缓存体积。
- q 之间只推进输入 channel stride 与权重指针；输出指针在 q 结束后才推进。
- 首行/首列先保留 HC-CV33 exact border 路径，先优化占绝大多数的热区。
- 反汇编检查热循环：无向量 spill/reload；输出 load/store 数符合单写预期；q 循环计数为 2；FMLA 数与父路径一致。

### 5.3 实验设计

- 父版本固定为 HC-CV33 唯一正式 KEEP 组合。
- 单变量 C：`q_fused={0,1}`；不同时改变 H、边界或线程策略。
- 先做 kernel/block screen，再做 whole-model 9 重启 fixed100。
- 增量 KEEP：paired mean 与 20% trimmed mean saving 均 `≥0.10 ms`，至少 7/9 胜，P95 中位不回退，CV 均 `≤1.5%`。
- 未达到增量门槛则保留 HC-CV33，不因理论流量节省强行叠加。

## 6. HC-CV35：conv7 行分块 × no-pad

conv7 不直接复制 conv2 的 H。先做 `H={4,5,8,10}` 独立扫描，再冻结唯一 H 做 2×2 因子。

特殊风险：

- 原路径已有 8 个 p-task，空间化可能因任务开销、权重局部性或跨 4 核 L3 簇迁移而回退。
- H5 的收益来自输入 stripe 的 L2 复用，而不是“从 4 核扩到 8 核”；报告必须使用正确机制解释。
- no-pad 仍只需处理首行和首列，但 q=8，冷边界点内核调用次数更多；需单独量边界占比。

若 A 失败但 B 成功，只保留 no-pad；若 A 只在 B=1 时成功，登记 A×B 条件效应，不能宣称 A 独立 KEEP。

## 7. HC-CV36：conv7 output-stationary

conv7 的 q=8 使 output-stationary 理论上比 conv2 更有价值，但寄存器生命周期、输入指针更新和权重流更长。实验分两级：

1. `U4-QLOOP`：4 空间累加器，汇编内 q=8 循环；目标是最大化空间 ILP并消除 8 次部分和回写。
2. 仅当 U4 出现明确前端/寄存器问题时测试 `U2-QLOOP`，不得同时改变其他变量。

conv7 fixed100 的增量门槛与 HC-CV34 相同。若该层单项收益小于 `0.10 ms`，不进入完整视频门禁；若 conv2+conv7 累积通过，则对累计二进制做统一全视频门禁和 leave-one-out 贡献复核。

## 8. 后备路线：indirect convolution，而非 im2col

Indirect Convolution 用指针表表达 stride/padding，避免 im2col 数据重排，适合把多种卷积形状统一到 modified-GEMM 微内核。但对当前两层有三个现实风险：

- NCNN 已有高效 pack8 direct 汇编；指针追踪和通用微内核可能抵消免 padding 收益。
- conv2 输出通道只有 32，GEMM 化的 packing/调度成本更难摊薄。
- 接入范围、正确性面和构建风险显著高于 exact-shape direct 路径。

因此只有以下任一条件满足才启动后备路线：

- HC-CV33 的空间+no-pad 组合净收益 `<0.10 ms`；
- HC-CV34 的 output-stationary 因寄存器/指令前端问题无法实现；
- 需要把同一机制泛化到多个 SGEMM/高通道 stride-2 层，direct 专用代码量失控。

后备路线先只做 primitive microbenchmark 与内存峰值比较，不立即替换整网实现。

## 9. 测量与污染审计

- `OMP_NUM_THREADS=8`、`taskset -c 0-7`、governor=performance。
- 同一二进制通过环境变量选择 C0/Candidate；静态环境变量在进程启动时冻结。
- 固定 100 帧，warmup=10；独立进程重启；P/C 交替顺序。
- 记录 mean、p50、p95、min、max、CV、温度、CPU busy、进程快照和执行顺序。
- 若单次 `mean/p50 > 1.10`，整对作污染无效并原样移入 `invalid/`，不得只删除较慢路线。
- 所有 invalid 原始 JSON、stdout/stderr 与判定原因保留。
- profile 构建只诊断层耗时；release-equivalent fixed100 才能登记 whole-model 贡献。
- 最终晋级要求完整视频逐场景 3 个有效配对、所有帧完成、输出一致、P95 不回退、重启 CV 合格。

## 10. 必须输出的贡献台账

每个正式因子实验至少报告：

| 字段 | 含义 |
|---|---|
| `effect_A` | 空间行块主效应 |
| `effect_B` | no-pad 主效应 |
| `effect_AxB` | 两项交互效应 |
| `effect_C_incremental` | output-stationary 相对已冻结 foundation 的增量 |
| `combo_vs_parent` | 最终组合相对上一正式父版的净效应 |
| `leave_one_out` | 去掉每项优化后的实际回退，用于复核归因 |
| `correctness_scope` | 常量填充、真实 fixed100、中间 blob 与最终输出覆盖范围 |
| `contamination` | 无效配对数量、原因与重跑映射 |

组合净收益不能重复分摊给 A、B、C；出现负交互时也必须如实登记。

## 11. 停止规则

- byte 不一致：`DROP_CORRECTNESS`，不进入测速解释。
- 任务未覆盖预期 CPU、exact branch 未命中或 no-pad 仍调用全图 padding：`INVALID_IMPLEMENTATION`。
- screen 未达门：`DROP_SCREEN`，不做 9 重启。
- 9 重启未达预注册增量门：`DROP_PERFORMANCE` 或 `DROP_STABILITY`。
- fixed100 KEEP 但视频门失败：保留 fixed100 结论，部署版本不晋级；独立审计不得覆盖原失败记录。
- direct 路线连续两项负结果：停止在同一微内核上继续盲扫，转入 indirect-convolution primitive 评估。

## 12. 一手资料与本项目映射

- [Arm Compute Library](https://github.com/ARM-software/computelibrary)：同时保留 Direct、GEMM、Winograd 与 indirect-GEMM，支持“按形状选择算法”而非单一路线替换。
- [SConv：Convolution Slicing Optimization](https://arxiv.org/abs/2303.04739)：支持按缓存层级做 3D slicing、降低 packing；映射到本项目的行块/L2 工作集设计。
- [High Performance Zero-Memory Overhead Direct Convolutions](https://proceedings.mlr.press/v80/zhang18d.html)：支持无额外中间内存、寄存器与 cache blocking 的 direct 路线。
- [The Indirect Convolution Algorithm](https://arxiv.org/abs/1907.02129)：作为 direct 失败后的无 im2col 后备，不直接迁移论文倍数。
- [Arm Neon 优化与反汇编检查](https://developer.arm.com/community/arm-community-blogs/b/operating-systems-blog/posts/arm-Neon-optimization)：约束 output-stationary 的寄存器分配与 spill 审计。
- [NCNN pack8 3×3 FP16 direct 源码](https://raw.githubusercontent.com/Tencent/ncnn/master/src/layer/arm/convolution_3x3_pack8_fp16s.h)：本轮算术顺序、任务结构和数据流判断的直接源码依据。

外部论文只提供机制与风险清单；任何倍数都不能迁移成飞腾主机上的预期成果。最终结论只认本机配对实验。

## 13. 当前执行状态

- `HC-CV32-FORMAL-VIDEO-R2`：运行中；用于排除 R1 单次长尾污染并决定 HC-CV32 是否成为正式父版。
- `HC-CV33`：协议、补丁、开发正确性、tile sweep、2×2 因子和独立 9 重启三路正式复现脚本已准备；Python/JSON/Bash 静态检查通过，等待 HC-CV32 R2 门禁。
- `HC-CV34–36`：机制和门槛已冻结；实现只在前一阶段 KEEP 后启动，避免在失败 foundation 上堆叠变量。

## 14. 2026-07-29 执行后更新：计划与实测分离

本节是执行结果，不回写或美化上面的预注册假设。原计划中的编号在实际探索中因新发现被重新占用，因此后续引用必须以完整实验 ID 为准，不能只写“HC-CV35/36”。

| 实验 | 结果 | 关键实证 | 处置 |
|---|---|---|---|
| `HC-CV33-CONV2-DEV-R1` | `DROP_CORRECTNESS` | no-pad 边界使用 stock x1 内核；首个无 padding 输出在 byte 6 已不一致 | 原样保留；证明数学等价不等于 FP16 逐位等价 |
| `HC-CV33-CONV2-DEV-R2` | `DEV_BYTE_EXACT_PASS` | 边界改为 stock x4 分组；7 种填充值×`blob3/blob4/out0` 全部逐字节一致；H10 的 16 个任务覆盖 8 核 | 进入 tile/因子筛选 |
| `HC-CV33-CONV2-TILE-SWEEP-R1` | 诊断选 H10 | H10 在 3/3 配对中位节省 `0.2055 ms`；H16 仅 2/3，H20 P95 失败，H32/H40 回退 | H10 仅作预注册候选，不直接申报收益 |
| `HC-CV33-CONV2-FACTORIAL-R1` | `DROP_CONV2_SCREEN` | 5 个有效块：tile10 paired 中位 `-0.0878 ms`；no-pad `-0.7934 ms`；组合 `-0.2852 ms` | 不进入正式 9 重启 |
| `HC-CV34-CONV2-PHASE-TRACE-R2` | `DIAGNOSTIC_COMPLETE` | 插桩层内：C0 总计 `1.33023 ms`，tile10 `0.72543 ms`，no-pad `0.98789 ms`，组合 `0.52745 ms` | 证明卷积局部确实变快，整网回退来自层外状态变化 |
| `HC-CV35-CONV2-ALLOCATOR-SCREEN-R1` | `SELECT_ALLOCATOR_SCREEN` | 对 no-pad 路径只分配、不写入与 padded tensor 等尺寸的 workspace reservation；`r10` 相对同二进制 C0 中位节省 `0.8416 ms`、截尾 `0.704686 ms`、9/9 | 锁定“取消 padding 流量但保持 allocator 轨迹”机制 |
| `HC-CV36-CONV2-FINAL-R1` | `KEEP_CONV2_FIXED100` | 9/9；父版→候选中位/截尾节省 `0.8579/0.847814 ms`；同二进制 C0→候选 `0.7602/0.767543 ms`；P95 正收益 | 触发独立完整视频门禁 |
| `HC-CV36-CONV2-FORMAL-VIDEO-R1` | `INVALID_COMPAT_SHIM` | 兼容汇总器读取旧 gate key，尚未编译视频 runner、无计时样本 | R1 原样保留；R2 只修 gate-key 兼容 |
| `HC-CV36-CONV2-FORMAL-VIDEO-R2` | `DROP_VIDEO_CONV2` | 25,794 帧完整且 decoded frame 逐帧一致；加权推理 `27.829274→26.978735 ms`，节省 `0.850539 ms`、`1.031526×`；完整管线 `1.018132×`；唯一失败门是 Hanoi `2/3` 而非要求的 `3/3` | 不晋级、不重跑到碰巧通过；HC-CV32 继续作为部署父版 |
| `HC-CV37-CONV2-QLOOP-NOT-TRIGGERED-R1` | `NOT_TRIGGERED_FOUNDATION_GATE` | 协议要求 HC-CV36 视频 KEEP，实际为 DROP | 禁止在未晋级 conv2 路线上继续堆叠 |
| `HC-CV38-CONV7-PADDED-QLOOP-DEV-R1` | `INVALID_PATCH_ANCHOR` | 补丁器在完整 translation unit 找到 2 个 padding 锚点；2 秒内退出，编译和测量样本均为 0 | R2 仅把补丁作用域限定到 `forward_fp16sa`，算法和门槛不变 |

### 14.1 HC-CV36 视频的完整解释

三个场景的有效结果为：

| 场景 | 父版推理 | 候选推理 | 节省 | 配对胜场 | 推理 P95 变化 |
|---|---:|---:|---:|---:|---:|
| Hanoi | `26.745200` | `26.129567` | `0.615633 ms` | `2/3` | 改善 `2.648%` |
| North Beach | `28.350100` | `27.326300` | `1.023800 ms` | `3/3` | 改善 `1.879%` |
| Slovenska | `28.145933` | `27.303700` | `0.842233 ms` | `3/3` | 改善 `3.257%` |

Hanoi 三个 paired saving 为 `+0.9839/-0.0250/+0.8880 ms`。`-0.0250 ms` 在工程上接近噪声，但预注册门槛写的是每场景 `3/3`，不是“中位为正”或“允许 ±0.05 ms 等价区间”。因此结论只能是：

- 该机制有强烈且跨场景的正收益证据；
- 该二进制没有通过我们自己冻结的部署门；
- 可作为后续机制设计依据，但不能替换 HC-CV32，也不能把 `0.850539 ms` 写成正式部署贡献。

## 15. 新发现：allocator 轨迹是卷积优化的一等变量

HC-CV34 与 HC-CV35 共同证明，本项目不能把卷积看成一个与整网隔离的纯函数：

1. no-pad 让 conv2 层内从约 `1.33023→0.98789 ms`，H10+no-pad 进一步到 `0.52745 ms`；
2. 但直接删除 padded tensor 改变了 workspace 生命周期、后续 top tensor 地址和 cache set/color，整网反而变慢；
3. 保留一个同尺寸、完全不写入的 workspace reservation 后，padding 的内存流量被删除，而 allocator 顺序被保留，整网收益重新出现；
4. 因此后续所有 no-pad 实验必须同时提供：纯 no-pad、no-pad+等尺寸 reservation、同二进制 padded control。只报层内 kernel time 不足以说明整网收益。

reservation 保留了原 padding tensor 的空间占用，优化的是读写流量而不是峰值内存；报告中不得宣称“零额外内存”。后续也不扫描地址余数挑最快 cache color，以免形成不可复现的过拟合。

## 16. 输出驻留的预算需要拆成两个独立因子

原计划把 output-stationary 的理论上限一次写成“只保留最终单写”。实际实现应拆成两步，才能量化贡献并控制风险。

### 16.1 因子 Q：跨 q 保持部分和，保留 bias fill

| 层 | 父路径输出流量 | Q 候选 | Q 可删除 |
|---|---:|---:|---:|
| conv2，q=2 | `7.8125 MiB` | `4.6875 MiB` | `3.1250 MiB` |
| conv7，q=8 | `13.28125 MiB` | `2.34375 MiB` | `10.9375 MiB` |

Q 的候选仍先把 bias 写入输出，然后热内核只 load 一次、跨全部 q 保持 `v28–v31`、最终 store 一次。这样只改变 q 循环位置，便于证明逐位正确。

### 16.2 因子 B：寄存器直接初始化 bias

只有 Q 已正确且过速度门后，B 才把热区累加器直接从 bias 初始化；边界区域仍单独初始化。B 再删除一次 bias fill 与一次初始输出 load：conv2 额外 `3.125 MiB`，conv7 额外 `1.5625 MiB`。Q 与 B 必须分别测速，不把两者合并后重复归因。

## 17. 深度调研映射到当前飞腾内核

- [nDirect](https://eprints.whiterose.ac.uk/id/eprint/202768/) 用 ARMv8 的 32 个 128-bit 向量寄存器联合选择空间块和输出通道块，并明确把 input/filter/output 同时驻留寄存器作为约束；这与当前内核 `v0–v15` 输入、`v16–v23` 权重、`v28–v31` 四个输出累加器的结构直接对应。
- [Communication-Optimal Convolutional Neural Nets](https://arxiv.org/abs/1802.06905) 给出的核心结论是优先减少层级间数据移动；在本项目中应体现为 q 部分和不落地、输入 stripe 在同一私有 L2 内跨 p 复用，而不是只增加算术 unroll。
- [SConv](https://arxiv.org/abs/2303.04739) 与 [direct-convolution 多核分析](https://doi.org/10.1109/ACCESS.2023.3283312) 都强调按 cache 容量选择循环切片和并行维；这支持 conv7 的 H4/H5 有界扫描，但不支持把论文倍率迁移到 D3000。
- [Efficient Direct Convolution Using Long SIMD Instructions](https://ppopp23.sigplan.org/details/PPoPP-2023-papers/26/Efficient-Direct-Convolution-Using-Long-SIMD-Instructions) 指出 cache conflict 可让更宽/更激进的 SIMD 分块反而变慢；这与 HC-CV35 的 allocator/cache-color 现象一致，也是禁止无界扫 tile/color 的依据。
- [NCNN stock pack8 FP16 源码](https://raw.githubusercontent.com/Tencent/ncnn/master/src/layer/arm/convolution_3x3_pack8_fp16s.h) 显示 q 在空间循环外、每个 q 都 load/store 输出；它是本轮 Q 因子静态流量计算和 FMLA 顺序冻结的直接依据。

### 17.1 P2 双输出-pack 寄存器块为何可行

stock x4 asm 的 clobber 集使用 `v0–v23` 与 `v28–v31`，`v24–v27` 未使用。因此可以形成 `U4×P2`：

- `v24–v27` 保存第一个输出 pack 的 4 个空间累加器；
- `v28–v31` 保存第二个输出 pack 的 4 个空间累加器；
- 对每组仍在寄存器中的输入，依次载入 p0、p1 权重并更新各自累加器；
- 每个输出内部的 q→kernel-position→lane 顺序不变，只在两个独立输出之间插入指令，所以具备 byte-exact 的实现基础；
- 输入 load 理论上可在每对 p 之间复用一次，但 32 个向量寄存器被完全占满，任何额外临时寄存器都会导致 spill，必须用反汇编硬门禁。

P2 的风险高于 q-loop，不作为第一枪；它只在 Q 已证明正确、并且 PMU/指令计数表明 input load/issue 仍是限制时启动。

## 18. 从现在开始的实验顺序

### P0：HC-CV38 conv7 padded q=8 output-stationary

直接从已通过视频的 HC-CV32 父版开始，不带入 HC-CV36。第一轮故意保留 padding、8 个 p-task、bias fill 与独立 `silu_92`，唯一变量是 q-loop：

- 目标删除 `10.9375 MiB/帧` 逻辑输出往返；
- `blob20`、`blob21`、`out0` 覆盖 7 个合成输入与 fixed100，全部 byte-identical；
- 反汇编要求单个 q back-branch、每 x4 组一个 output load/store、热区零 vector spill；
- 5 个有效三路块，C0→Q paired 中位至少 `0.10 ms`、4/5 获胜、P95 不回退、CV `≤1.5%`；
- 过 screen 后才跑独立 9 重启和完整视频。

### P1：按 HC-CV38 诊断选择一个、且只能一个变量

1. 若 Q 明确获益：做 bias-in-register，量化 Q→Q+B 增量。
2. 若 Q 正确但因 q-loop 控制开销回退：conv2 仅测试 q=2 fully-unrolled；conv7 q=8 不复制八份大内核。
3. 若 Q 后仍由 input load/issue 限制：测试 `U4×P2`，先只做 conv7 hot x4；任何 spill 立即 DROP。
4. 若 padding 仍是大头：测试 conv7 no-pad+等尺寸 reservation，并把边界 scratch 从 `99×8p×8q=6336` 次构造降到 `99×8q=792` 次；先冻结 scratch-hoist，再扫 `H={4,5,8}`。
5. 若独立 `silu_92` 仍显著：先做 stripe 内 exact SiLU epilogue以删除第二个 OpenMP region并复用热 cache；寄存器内 exp/div 只在该版本已过门后单独评估。

### P2：direct 路线止损后的后备

只有连续两个独立 direct 因子未达 `0.10 ms` 才启动 indirect-convolution primitive。它必须先报告指针表构造、packing、峰值 workspace 与 microkernel 的含税时间；不直接接入整网，更不恢复已有负证据的通用 im2col/Winograd/KleidiAI 路线。

### 现实收益区间

静态删除的 MiB 不是可兑现毫秒。结合 conv2 层内时间、HC-CV36 视频证据和 conv7 当前约 `1.3389 ms` 的诊断预算，下一阶段合理目标是：

- conv7 Q 单项 whole-model `0.10–0.30 ms`；
- Q+B 或 Q+P2 累计 `0.20–0.50 ms`；
- 再叠加通过独立门禁的 no-pad/L2 或 SiLU，整阶段争取 `0.30–0.80 ms`。

超过此区间只能由本机配对数据证明，不能由论文倍率或静态带宽预算推导。
