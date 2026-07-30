# HALO-Core：HC-CV38 后卷积深度调研与下一轮执行计划

更新时间：2026-07-29  
目标平台：飞腾 D3000 EN8-C，8 核、2.5 GHz、每核 512 KiB L2  
当前部署父版：`HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-FORMAL-VIDEO-R1`，完整视频门禁 `KEEP_VIDEO_CONV7_SPARSE`  
待晋级候选：`HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1`，fixed100 已通过，完整视频门禁运行中

## 1. 结论先行

HC-CV40 已完成跨三场景闭环，conv2 新实现也已完成两次严格失败和一次正式 fixed100 晋级。当前执行顺序已经由预测变为实测驱动：

1. 完成正在运行的 HC-CV44 三场完整视频门；通过才把 `0.8126 ms` fixed100 中位收益登记为部署增量；
2. 若 HC44 晋级，立即重做一次轻量 layer profile，确认 conv2 降温后的排序；
3. 下一主攻点预注册为 `conv4` 的 8 路空间行分块。它是 `160²×16→160²×8, 3×3s1`，输出只有一个 pack8，stock 只按 `p` 并行，当前只能产生一个主任务；
4. conv4 第一变量只改变并行维：保留现有 padding 与微核，固定 `H=20` 形成 8 个不相交输出行任务；通过后才单独测 implicit/sparse border；
5. conv7 H5、conv44 两输入路径审计和 indirect convolution 依次作为后备；conv6 已命中现有 P2/N6 优化，不重复开发。

本轮新增结果如下：

| 实验 | 机制 | 关键结果 | 严格结论 |
|---|---|---|---|
| `HC-CV38-CONV7-PADDED-QLOOP-DEV-R2` | q=8 输出部分和驻留 | control→q-loop 中位节省 `0.1715 ms`，4/5 胜；P95 中位 `-0.0513 ms` | `DROP_QLOOP_SCREEN` |
| `HC-CV39-CONV7-SPARSE-PADDING-DEV-R2` | 只物化边界 padding、保留全尺寸 allocation | 中位节省 `0.3682 ms`，P95 改善 `0.5855 ms`，父版→候选中位 `0.5993 ms`；仅 3/5 胜 | `DROP_SPARSE_PAD_SCREEN` |
| `HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-DEV-R1` | sparse padding + 单体汇编 thunk | 中位节省 `0.3960 ms`，5/5；P95 改善 `0.4152 ms`；候选 CV `0.2629%` | `SELECT_OUTLINED_SPARSE_SCREEN` |
| `HC-CV40-CONV7-SPARSE-PADDING-OUTLINED-FORMAL-R1` | 9 个父版/control/候选三路交替区组 | 父版→候选中位/截尾节省 `0.4787/0.5275 ms`，8/9；P95 `+0.6526 ms`；control→候选 `0.3478/0.3687 ms`，8/9 | `KEEP_CONV7_SPARSE_FIXED100` |
| `HC-CV40-…-FORMAL-VIDEO-R1` | 三场完整视频、每场 3 个有效配对 | 加权推理节省 `0.467249 ms`、`1.017084×`；完整管线 `1.009260×`；25,794 帧、三场均 3/3 | `KEEP_VIDEO_CONV7_SPARSE` |
| `HC-CV41-HC40-CURRENT-PROFILE-R2` | HC40 无插桩 control + 分层诊断 | release `29.8205 ms`；卷积 `20.9134 ms/66.50%`；conv2 `1.3164 ms` 为第一热点 | `PROFILE_ONLY_NO_SPEED_CLAIM` |
| `HC-CV42-CONV2-OUTLINED-H10-DEV-R1` | H10/no-pad + 单体 thunk | control→候选中位 `0.7737 ms`、5/5，但 control CV=`1.5486%` | `DROP_OUTLINED_CONV2_SCREEN` |
| `HC-CV43-CONV2-LAYOUT-ISOLATED-DEV-R1` | 将候选函数隔离到独立 text section | 中位 `0.8594 ms`、5/5，但父版→control=`-0.1549 ms`，越过 `0.15 ms` 中立门 `0.0049 ms` | `DROP_LAYOUT_ISOLATED_CONV2_SCREEN` |
| `HC-CV44-CONV2-SHAPE-FIRST-DEV-R1` | shape-first 冷分支 + text 隔离 | control→候选中位/截尾 `0.9193/0.9306 ms`、5/5；父版→control `-0.0912 ms` | `SELECT_SHAPE_FIRST_CONV2_SCREEN` |
| `HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1` | 同一冻结二进制 9 个三路区组 | 父版→候选中位/截尾 `0.8126/0.823129 ms`、9/9；control→候选 `0.8237/0.825971 ms`、9/9 | `KEEP_CONV2_SHAPE_FIRST_FIXED100`；视频门运行中 |

因此，当前不是继续试参数，而是完成 HC44 跨内容闭环并转向存在明确并行度缺口的 conv4。

## 2. 当前可申报与不可申报的边界

### 2.1 当前正式父版

`HC-CV40` 已成为当前正式父版。它继承 HC-CV32，并新增 conv7 sparse-padding outlined 路径；新增部分已通过：

- fixed100：父版→候选中位/20% 截尾节省 `0.478700/0.527529 ms`，8/9；
- 三段完整视频：加权推理 `27.817597→27.350348 ms`，节省 `0.467249 ms`，加速 `1.017084×`；
- 完整管线 `49.923545→49.465494 ms`，加速 `1.009260×`；
- 25,794 帧完整，Hanoi/North Beach/Slovenska 均 3/3，代表输出逐帧一致，十项门禁全过。

### 2.2 后续卷积结果的口径

- `HC-CV36` 的 conv2 路线 fixed100 节省约 `0.85 ms`，完整视频也有 `0.850539 ms` 加权正收益，但 Hanoi 只有 2/3，因此没有晋级。
- `HC-CV38`、`HC-CV39` 均有正中位收益，但各自漏掉一个冻结门，不能登记为正式部署贡献。
- `HC-CV40` 的 `0.467249 ms` 完整视频收益可以作为正式部署增量。
- `HC-CV42/43` 的大幅正收益因各漏一项预注册稳定门而严格 DROP；它们只用于解释代码布局机制。
- `HC-CV44` fixed100 已通过，但完整视频完成前仍是条件 KEEP，暂不加入部署累计加速。
- layer profile 的毫秒数只用于排序，不能与 release 或视频数值直接相减。

## 3. 当前卷积热点与物理约束

HC-CV41 在当前 HC40 父版上重新测得：无插桩 release 三次均值 `29.820500 ms`、CV `1.09294%`；profile 网络 `31.447 ms`，层计时覆盖 `91.9247%`，所有层各 300 次。profile 构建仅用于定位，不能与 release 延迟直接相减：

| 层 | 诊断耗时 | 形状 | 当前判断 |
|---|---:|---|---|
| `conv_2` | `1.316400 ms` | `320²×16 → 160²×32`, 3×3s2 | HC44 fixed100 已把整网均值降低约 `0.82 ms`；待视频与新 profile 确认降温 |
| `conv_7` | `1.212433 ms` | `160²×64 → 80²×64`, 3×3s2 | HC40 后仍是第二热点；可追加 H5，但结构性机会弱于 conv4 |
| `conv_1` | `1.212167 ms` | `640²×3 → 320²×16`, 3×3s2 | 已由 HC32 正式优化；继续融合收益门不足 |
| `conv_4` | `0.973967 ms` | `160²×16 → 160²×8`, 3×3s1 | 输出 pack 数为 1，stock 按 p 并行只用 1 个主任务；下一结构性主攻点 |
| `conv_6` | `0.956833 ms` | `160²×48 → 160²×64`, 1×1s1 | 8 个输出 pack 可占满 8 核；优先做双输出 pack 输入复用 oracle |
| `conv_44` | `0.893433 ms` | 待补 shape 映射 | 先完成参数/调用路径审计，禁止只凭编号动手 |
| `conv_12` | `0.754167 ms` | `80²×128 → 40²×128`, 3×3s2 | 算术密集；排在 conv4/conv6 后 |

卷积合计 `20.9134 ms`，占 profile 网络 `66.5036%`；Swish、Concat、Slice 分别为 `3.9831/1.4965/0.5762 ms`。D3000 上 `perf` 命令不可用（exit 127），该缺口已原样记录，不用估算计数器替代。

### 3.1 conv7 算术压力

conv7 每帧包含：

- 标量 MAC：`80×80×64×64×3×3 = 235,929,600`；
- pack8 FP16 向量 FMLA：`235,929,600 / 8 = 29,491,200` 条；
- 按 `1.3389 ms` 和 8 核 2.5 GHz 折算：约 `1.10` 条向量 FMLA/核/周期。

这不是硬件峰值声明，但足以说明算术管线已被高强度使用。只减少 L1 输出往返不会线性换成整层加速，HC-CV38 的 `10.9375 MiB → 0.1715 ms` 正是这一限制的实证。

### 3.2 conv7 padding 压力

完整显式 padding 每帧至少产生：

| 项目 | 字节 |
|---|---:|
| 原输入读取 `160×160×64×2` | `3,276,800` |
| padded 写入 `162×162×64×2` | `3,359,232` |
| 合计 | `6,636,032 B = 6.328613 MiB` |

对于 pad1/s2 且输入为偶数的形状，只有顶行和左列会越界；右侧与下侧不需要零值。按 stock x4 分组：

- 总组数：`80×(80/4)=1600`；
- 边界组：顶行 20 组 + 其余 79 行的首组 = `99`；
- 直接读取原输入的内部组：`1501`；
- 边界组仅占 `6.1875%`。

HC-CV39 仍分配相同的 `162×162×8 pack8` workspace，只物化顶端三行和左条带：

| 项目 | 字节 |
|---|---:|
| 原输入读取 | `202,752` |
| sparse workspace 写入 | `244,224` |
| 合计 | `446,976 B = 0.426270 MiB` |
| 相对完整 padding 删除 | `6,189,056 B = 5.902344 MiB` |

峰值 workspace 不变，allocator 顺序不变；优化的是 padding 读写，不是内存占用。

## 4. HC-CV38：为什么流量大降但只得到小幅、不稳定收益

HC-CV38 把四个空间输出 `v28–v31` 跨 q=8 保持在寄存器中：

- 正确性：7 种合成填充值与 fixed100 的 `blob20/blob21/out0` 全部 byte-identical；
- 实现：1 次命中，8 个 p-task 覆盖 CPU0–7；一个 q 回跳；每 x4 组一次输出 load/store；无 vector spill；
- 逻辑输出往返减少 `10.9375 MiB/帧`；
- same-binary control→q-loop：配对节省 `[+0.1626,+0.2359,+0.1715,+0.5077,-0.1213] ms`；
- 中位 `+0.1715 ms`、4/5 获胜，但 P95 中位 `-0.0513 ms`；
- 冻结父版→q-loop 中位只有 `+0.0376 ms`。

结论：output-stationary 机制成立，但 conv7 仍含 2,949 万条 FMLA，算术占比高；同时微小收益容易被二进制布局、前端状态和系统尾延迟吞没。按预注册规则停止该实现，不继续在失败 foundation 上追加 bias-in-register。

## 5. HC-CV39：为什么 sparse padding 是强信号但仍未晋级

HC-CV39 R2 的五组 control→sparse mean saving 为：

`[-0.2884, +0.5702, +0.5318, -0.0418, +0.3682] ms`

对应 P95 saving 为：

`[-3.3856, +0.8302, +0.7188, -2.1373, +0.5855] ms`

关键判断：

1. 三个正配对都很大，不像随机的 `0.02 ms` 噪声；
2. 两个负配对由候选的长尾拉低，典型帧 p50 仍较快；
3. 候选 restart mean 的 CV 为 `1.2379%`，仍低于 1.5% 门，但只赢 3/5；
4. 同二进制 control CV 只有 `0.2779%`，说明候选执行形态放大了尾延迟敏感性；
5. sparse worker 为 `0x12c8` 字节，含三份静态 288-FMLA x4 主体，而 stock worker 为 `0x0ea4` 字节。

所以 HC-CV39 的下一步不是原样重跑，而是改变代码生成以缩减热 text，并保持算法、数据流和门槛不变。

### 5.1 HC-CV40 开发筛选结果

HC-CV40 把三份 inline x4 主体替换为一个 ABI 显式声明 clobber 的汇编 thunk：

- sparse worker：`0x12c8 = 4808 B → 0x02a8 = 680 B`；
- 唯一 thunk：`0x056c = 1388 B`；
- 合计热 text：`2068 B`，相对 HC-CV39 减少约 `57.0%`；
- thunk 内 288 FMLA、28 `ld1`、1 `st1`，无栈访问；caller 内 FMLA 为 0；
- 7 种合成填充、fixed100 的 `blob20/blob21/out0` 全部逐字节一致；
- 5 个有效块全部获胜；control→候选中位/配对均值节省 `0.3960/0.5601 ms`；
- P95 中位改善 `0.4152 ms`；父版→候选中位节省 `0.5226 ms`；
- 候选 CV 为 `0.2629%`，较 HC-CV39 的 `1.2379%` 显著下降。

开发筛选结论为 `SELECT_OUTLINED_SPARSE_SCREEN`。随后复用完全相同的冻结二进制完成了 9-triplet fixed100 门禁：

- 9/9 有效，0 个污染区组；全部温度漂移为 0–1°C；
- 父版→候选配对 mean 节省的中位/20% 截尾均值/配对均值为 `0.4787/0.527529/0.541700 ms`，8/9 胜；
- 父版→候选 P95 配对节省中位 `0.6526 ms`；
- 同二进制 control→候选中位/截尾节省 `0.3478/0.368729 ms`，8/9 胜，P95 中位改善 `0.3200 ms`；
- 父版/control/候选 restart mean CV 分别为 `1.1202%/0.2668%/0.5903%`；
- 父版→同二进制 control 中位差只有 `0.0414 ms`，低于 `0.15 ms` 中立门。

因此 fixed100 决策为 `KEEP_CONV7_SPARSE_FIXED100`。随后三场完整视频门取得加权推理节省 `0.467249 ms`、三场均 3/3、25,794 帧完整和逐帧一致，正式决策为 `KEEP_VIDEO_CONV7_SPARSE`；HC-CV40 已晋级为部署父版。

## 6. 下一轮优先级

| 优先级 | 方案 | 理论收益源 | 主要风险 | 启动条件 |
|---|---|---|---|---|
| P0 | HC44 conv2 完整视频 | 验证 fixed100 的 `0.8126 ms` 是否跨内容成立 | 单场少数配对回退 | 运行中；三场必须均 3/3 |
| P1 | HC44 后轻量重画像 | 防止继续优化已降温的 conv2 | 插桩耗时不能作 release 贡献 | 视频 KEEP 后立即执行 |
| P2 | conv4 H20 空间任务化 | 把 stock 的 1 个 p-task 改为 8 个独立行任务 | OpenMP 开销、代码复制、false sharing | 只改并行维，保留现有 padding/微核 |
| P3 | conv4 implicit/sparse border | 删除约 `1.659 MB/帧` 的完整 padding 读写 | 四边界处理、allocator 布局 | H20 通过后独立归因 |
| P4 | conv7 sparse + H5 L2 slicing | 同一 11 行输入 stripe 跨 8 个 p 复用 | task/屏障开销、cache conflict | conv4 未过门或完成后仍有预算 |
| P5 | conv44 两输入调用路径审计 | 解释 `0.8934 ms` 热点的实际 shape、packing 与算法 | 动态/双输入语义，不可按普通静态卷积猜测 | 先补 trace，后决定 direct 或 GEMM |
| P6 | indirect-convolution primitive | 用零指针/指针表统一边界，无 full pad | 指针表、packing 和间接寻址含税成本 | 两个独立 direct 方案失败后 |

### 6.1 已完成：HC-CV40 代码体积稳定化

不能把普通 C++ `noinline` 直接用于 stock x4 block：AArch64 PCS 要求被调函数保存部分 `v8–v15`，会在每个 x4 调用产生向量 spill。HC-CV40 因此使用：

- 一个 naked AArch64 汇编 thunk，固定 `x0–x4` 为 output/r0/r1/r2/kernel；
- 一个内联调用包装器，用显式 clobber 告知编译器 `v0–v23,v28–v31` 被破坏；
- thunk 内恰好 288 FMLA、28 个 `ld1`、1 个 `st1`；
- thunk 和 caller 内任何 `[sp]` 向量保存/恢复都在计时前判 `INVALID_IMPLEMENTATION`。

开发门的 5 个三路配对、正式门的 9 个三路配对和三场完整视频均已通过。视频各场景推理节省为 Hanoi `0.649567 ms`、North Beach `0.295133 ms`、Slovenska `0.521633 ms`，均 3/3；完整管线 P95 也全部改善。

### 6.2 已完成：HC41 重剖析与层锁定

HC-CV41 已按以下口径建立新父版 profile：

1. 三次独立进程的分层 profile，只用于热点排名，不与 release 结果相减；
2. 对候选头三层做 padding/kernel/activation 分阶段计时，分清是数据搬运、算术还是尾处理为主；
3. 用 `perf stat` 采集 cycles、instructions、branch-misses、cache-misses 等计数器，只做机制佐证；若 D3000 PMU 不支持某事件，原样记录为不可用，不用软件估计冒充。

R1 因脚本错误假设 HC25 CSV 存在而在计时前退出，登记为 `INVALID`；R2 改为解析 HC25 不可变原始 layer log，输出逐字节一致、覆盖 `91.9247%`，决策为 `PROFILE_ONLY_NO_SPEED_CLAIM`。新排名确认 conv2 第一，但也暴露 conv4 的单任务并行缺口。PMU 因主机无 `perf` 可执行文件而不可用，保持缺失状态。

### 6.3 已完成 fixed100：conv2 单体汇编稳定化

HC-CV36 不是算法收益不足：它在 fixed100 中父版→候选中位/截尾节省 `0.8579/0.847814 ms`、9/9 胜；完整视频加权节省 `0.850539 ms`，仅因 Hanoi 第 2 对为 `-0.0250 ms` 而变成 2/3。原样重跑被禁止，但可以改变代码生成来解决稳定性。

HC-CV36 的数据流本身与 D3000 缓存匹配很好：H10 每个空间任务需要 21 行输入 `215,040 B`、10 行全 p 输出 `102,400 B`和全权重 `9,216 B`，合计 `326,656 B`，约占 512 KiB 私有 L2 的 `62.3%`；160 个输出行恰好产生 16 个任务，每核两个。同时 no-pad 路径去掉约 `6.29 MiB` 的 322×322×2-pack8 padding 读写，仅保留 `3,317,888 B` 虚工作区 allocation 以稳定 allocator 顺序。这些是保留它而非换算法的原因。

对冻结 HC-CV36 object 的反汇编表明：

- 自定义 OpenMP worker 大小 `0x229c = 8860 B`；
- 静态包含 `1144` 条 FMLA、`153` 条 `ld1`和 `6` 条 `st1`，显示热 x4 主体及边界体被多份物化；
- 作为对照，HC-CV40 的单体 x4 thunk 只有 `1388 B`、288 FMLA，caller+thunk 合计 `2068 B`。

新方案只保留 HC-CV36 已验证的 `H10 + no-pad + 全尺寸仅保留 allocation` 数据流，把内部 x4 主体改成 HC-CV40 式 naked thunk。正式三路是：

- P：冻结的新部署父版；
- C0：新二进制但 conv2 开关关闭，验证代码布局中立；
- C1：同一新二进制开启 outlined conv2，量化唯一增量。

进入计时前通过了 7 种合成边界、fixed100 `blob20/blob21/out0` 逐字节一致、命中一次、16 个任务覆盖 CPU0–7；worker `1208 B`、0 FMLA，唯一 thunk `1388 B`、288 FMLA、28 `ld1`、1 `st1`且无 spill。三次结构变量严格逐步推进：

1. HC42 已有中位 `0.7737 ms`、5/5，但 control CV=`1.5486%>1.5%`，DROP；
2. HC43 隔离候选 text 后中位 `0.8594 ms`、5/5，但父版→control 中位 `-0.1549 ms`，只超中立门 `0.0049 ms`，仍严格 DROP；
3. HC44 把完整 shape 判断放在 feature flag 读取之前，并将冷候选放入 `.text.hc_cv44`。screen 父版→control=`-0.0912 ms`，所有门通过；formal 父版→候选中位/截尾 `0.8126/0.823129 ms`、9/9，control→候选 `0.8237/0.825971 ms`、9/9，P95 分别改善 `0.5515/0.7002 ms`。

HC44 fixed100 决策为 `KEEP_CONV2_SHAPE_FIRST_FIXED100`。完整视频必须复用相同 library 哈希，父版为 HC40；在视频决策前不登记部署贡献。

### 6.4 P2：conv4 的三路归因式空间任务化

conv4 的实测形状为 `160×160×2 pack8 → 160×160×1 pack8, 3×3s1,pad1`。stock `conv3x3s1_pack8_fp16sa_neon` 的 OpenMP 循环是 `for (p=0; p<outch; p++)`；这里 `outch=1`，所以即使配置 8 线程，也只有一个线程执行主体。该层每帧有：

- 标量 MAC：`160×160×16×8×9 = 29,491,200`；
- pack8 向量 FMLA：`160×160×16×9 = 3,686,400`；
- HC41 诊断耗时 `0.973967 ms`，几乎与八核执行、算术量约 8 倍的 conv7 同一量级。

这构成比常规预取或 unroll 更强的结构性证据：conv4 不是“单核微核明显差”，而是外层并行维不适合低输出通道层。

首轮固定 `H=20`，把 160 个输出行切成恰好 8 个任务，每核一个。每个任务的近似私有工作集为：

| 项目 | 计算 | 字节 |
|---|---:|---:|
| padded 输入 stripe | `(20+2)×162×2 pack×16 B` | `114,048` |
| 输出 stripe | `20×160×1 pack×16 B` | `51,200` |
| 全权重 | `1×2×9×8×8×2 B` | `2,304` |
| 合计 |  | `167,552 B`，约为 512 KiB L2 的 `31.96%` |

H20 比 H10 更适合作为首个冻结值：H20 恰好 8 个等长任务、每任务仍远低于私有 L2；H10 会产生 16 个任务并增加一次调度轮次。H10 只保留为“若 H20 负载不均但机制成立”的第二结构变量，不做同轮择优。

HC45 不复制 1400 余行 stock 汇编，也不同时引入新微核。它只把同一函数的外层迭代空间从 `p` 改写成 `p×row_tile`，内层 x4 汇编、padding、权重顺序和每个输出元素的 q 累加顺序保持不变。开发门预注册三路：

- P：视频晋级后的冻结父版；
- C0：同一 HC45 二进制、feature flag 关闭，精确 shape 仍生成 1 个 H160 任务；
- C1：同一函数、同一内层汇编，固定 H20，生成 8 个空间任务。

C0→C1 只改变任务数，是空间并行净贡献；P→C0 验证 dispatcher/代码布局中立，P→C1 是可部署累计效果。完整 shape 判断必须先于 feature flag，这是 HC42/43 已实证的布局控制要求。每个任务只写独立整行，行大小 `2560 B`，不存在跨任务 cache-line 写共享。

计时前硬门：7 种合成填充值外加四角/四边 impulse，fixed100 比对 `blob12/out0`，P/C0/C1 全部 byte-identical；C1 恰好 1 次 shape hit、8 个 task、CPU0–7 全覆盖；反汇编确认 stock x4 主体只保留一份，FMLA/load/store 计数与候选前一致且无新增 spill。开发 5 个三路交替区组，正式 9 个三路区组。C1 相对 C0 与 P 的中位/20% 截尾节省都需 `≥0.15 ms`，至少 4/5（正式 8/9），P95 不回退，各路 CV `≤1.5%`。

理想 8 倍加速不可直接宣称；考虑 OpenMP、padding、共享内存带宽和非并行部分，本轮只把 `0.45–0.75 ms` 作为实验预算区间，不作为通过门槛。

### 6.5 P3：conv4 implicit/sparse border

只有 HC45 空间任务化通过后，才在同一 H20 父版上单独消除 padding。conv4 当前完整 padding 至少包含原输入读取 `160×160×2×16=819,200 B` 与 padded 写入 `162×162×2×16=839,808 B`，合计 `1,659,008 B/帧`。

3×3s1 的四边都会被使用，但边界仍稀疏。每行 40 个 x4 group、共 6400 组；顶/底两行 80 组，加上中间 158 行的首尾各一组 316 组，边界合计 `396/6400=6.1875%`，内部 `6004` 组可直接读取原图。HC46 设计为：

- 保留 `839,808 B` allocation 但不写满，稳定 allocator 顺序；
- 内部 6004 组直接读取原输入；
- 396 个边界组用每任务小临时区构造零边框；
- H20、thunk、任务数全部不变，从而只量化 padding 物化成本。

这一阶段尤其要增加 corner/edge impulse 测试，因为常量填充值不能充分暴露右边和下边索引错误。通过门与 HC45 相同；若 padding 净收益 `<0.10 ms`，保留 HC45，不继续做更复杂的 indirect table。

### 6.6 P4：conv7 H5 行分块

仅在新 profile 确认 conv7 仍值得追加时测，不把 H5 与 sparse 的贡献混在同一个首轮实验。预注册 H5 为主候选，H4/H8 只用于验证 cache 模型，避免从三个数字中事后挑选最快值。

按原输入估算工作集：

| H | 输入行 | 输入 | 全 p 输出 | 全权重 | 合计 | 判断 |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 9 | `184,320 B` | `40,960 B` | `73,728 B` | `299,008 B` | 稳妥，20 tasks |
| 5 | 11 | `225,280 B` | `51,200 B` | `73,728 B` | `350,208 B` | 主候选，16 tasks |
| 8 | 17 | `348,160 B` | `81,920 B` | `73,728 B` | `503,808 B` | 距 512 KiB 仅约 8 KiB |

H5 让每核正好执行两个 stripe task，且工作集占私有 L2 约 66.8%。H8 几乎填满 L2，容易因 runtime 元数据、栈和 conflict miss 回退。

### 6.7 后备：重新实现 looped q-stationary

HC-CV38 证明 q 驻留有 `0.1715 ms` 中位信号，但原实现只有 4/5 胜且 P95 中位回退 `0.0513 ms`，因此不能复用该候选或原样复测。新路线必须同时改变两点：

- 以环形 q-loop 重用单份 288-FMLA thunk，禁止展开成 8 份热 text；
- 在 `v28–v31` 保持 4 个输出部分和，q=0…7 完成后只写回一次。

这会删除 7 轮中间输出读+写：`7 × 2 × 80 × 80 × 64 × 2 = 11,468,800 B = 10.9375 MiB`。但它仍必须重新走正确性、反汇编、5 对 screen、9 对 formal 和完整视频，历史中位信号不作通关依据。

### 6.8 后备：为什么改为 `U2×P2` primitive

当前 x4/q 要同时持有 27 个输入向量、4 个累加向量和权重向量，32 个 SIMD 寄存器已经用满，所以 `U4×P2` 不可以无 spill 实现。改用两个空间输出与两个输出 pack：

- `U2` 需要 `3 行 × 5 位置 = 15` 个输入向量；
- 两个 p 合计 4 个累加向量；
- 分批保留 8 个权重向量；
- 理论合计 27 个向量寄存器，保留 5 个用于指针/临时值。

当前 U4 逻辑输入 load 为 `27×16×1600×8p×8q = 42.1875 MiB`；`U2×P2` 为 `15×16×3200×4p-pair×8q = 23.4375 MiB`，理论减少 `18.75 MiB`，而 thunk 调用数保持 102,400 不变。并行必须使用 H5 的 16 个空间任务，不能只按 4 个 p-pair 分工而浪费一半 CPU。先做单核 primitive 验证无 spill、逐位一致和净 cycles，然后才能进整网。

### 6.9 不重复优化 conv6，先查清 conv44

conv6 虽有 `0.956833 ms`，但当前 HALO-Core 已对它命中 `phyt_conv1x1s1_pack8_fp16sa_neon<6>`：两个输出 pack 共享输入，`collapse(2)` 同时按输出 pair 与空间 block 并行；HC-CV23 也已实测 tile `{2,4,6,8}` 并保留 N6。再次提出“P2 输入复用”会重复已完成路线，因此从下一轮删除。

conv44 为 `Convolution conv_44 2 1 ... 0=64 1=1 ... 6=16384 8=2 20=2`，具有两个输入，HC41 的通用 shape parser 没有打印其输入输出详情。下一步只做只读 trace：冻结两个输入的维度、elempack、weight 来源、实际分支和线程任务数。若它已经命中 SGEMM/动态权重路径，则按转换/packing/计算分阶段；若是静态 1×1 direct，再设计与现有 HC-CV03 不重复的候选。未补齐这些事实前，不对 `0.893433 ms` 猜算法。

## 7. 明确暂缓的路线

- bias-in-register：conv7 额外只删除 `1.5625 MiB`，且依赖未通过稳定门的 q-loop；暂缓。
- `silu_92` 融合：当前独立诊断约 `0.0616 ms`，即使完全消除也低于本轮 `0.10 ms` 单项门；暂缓。
- conv7 q=8 全展开：会复制八份 288-FMLA 主体，直接恶化 text footprint；禁止。
- Winograd：conv2/conv7/conv12 为 stride2，不适用当前 stride1 路径；conv4 虽为 3×3s1，但 HC-CV09 的完整分支选择没有晋级 shape。先兑现它明确的空间并行缺口；只有 direct H20 与 implicit border 两条独立路线都失败，且审计确认 HC-CV09 未覆盖当前精确 shape 时，才重新预注册 Winograd。
- im2col：仅展开矩阵约 `80×80×(3×3×64)×2 = 7.03125 MiB`，还未计输出与 GEMM packing；不适合当前窄形状。
- 通用库整体替换：无法量化单项自研贡献，且已有 ACL/KleidiAI/通用升级负证据。

## 8. 统一测量与晋级规则

所有候选继续使用同一口径：

- `taskset -c 0-7`、`OMP_NUM_THREADS=8`、`OMP_DYNAMIC=FALSE`、`OMP_WAIT_POLICY=PASSIVE`；
- 100 个固定真实视频张量，warmup=10；
- 独立进程重启，父版/同二进制控制/候选交替顺序；
- 记录 mean、p50、p95、min、max、CV、温度、CPU busy 和顺序；
- 任一路 `mean/p50 > 1.10` 时整块标为污染并原样保留；
- 7 种合成填充 + fixed100，至少比对目标层输入、目标层输出和 `out0`；conv4 额外加入四角/四边 impulse；
- screen 过后才运行独立 9 重启；fixed100 过后才运行三段完整视频；
- 正式贡献只认冻结父版→最终候选的同轮 paired 结果，并做 leave-one-out 复核。

线程绑定若要测试，必须作为独立 2×2 因子：`bind={0,1} × sparse={0,1}`。不得只给候选加绑定，也不得把新口径结果与旧 baseline 直接相减。

## 9. 48 小时资源安排

| 时间 | 飞腾主机 | 4-GPU 主机 | 输出 |
|---|---|---|---|
| 0–12 h | HC40 编译、正确性、screen、formal | 空闲；不启动无关训练 | 已完成：`KEEP_CONV7_SPARSE_FIXED100` |
| 12–18 h | HC40 三场完整视频；HC41 重画像 | 空闲 | 已完成：`KEEP_VIDEO_CONV7_SPARSE`；conv2 排名第一 |
| 18–30 h | HC42/43/44 三个预注册结构变量与 HC44 formal | 空闲 | 已完成：两次严格 DROP；`KEEP_CONV2_SHAPE_FIRST_FIXED100` |
| 30–38 h | HC44 三场完整视频、逐帧比对 | 空闲 | 运行中：`KEEP_VIDEO_CONV2_SHAPE_FIRST` 或冻结 DROP |
| 38–42 h | 若 KEEP：HC44 后轻量 profile；并实现 HC45 P/C0/C1 | 空闲 | conv4 trace、任务覆盖、正确性、反汇编 |
| 42–48 h | HC45 五个三路开发区组；若未触发则审计 conv44 | 空闲 | `SELECT_CONV4_H20` 或严格 DROP；完整失败台账 |

若任一阶段未过门，立即切到下一条预注册路线，不靠增加重复次数寻找有利结果。

## 10. 一手资料与本项目映射

- [NCNN pack8 FP16 3×3 源码](https://raw.githubusercontent.com/Tencent/ncnn/master/src/layer/arm/convolution_3x3_pack8_fp16s.h)：冻结 x4 指令序列、q/空间循环和输出往返计数的直接依据。
- [High Performance Zero-Memory Overhead Direct Convolutions](https://proceedings.mlr.press/v80/zhang18d.html)：支持寄存器块、cache blocking 和 direct 路线；论文倍率不迁移到 D3000。
- [Optimizing Direct Convolutions on ARM Multi-Cores](https://eprints.whiterose.ac.uk/id/eprint/202768/)：支持联合选择空间 tile、通道 tile 与多核并行维。
- [SConv](https://arxiv.org/abs/2303.04739)：支持按 cache 层级做有界卷积切片，并要求把 packing 含税计入。
- [Towards Effective Depthwise Convolutions on ARMv8](https://arxiv.org/abs/2206.12124)：提供 implicit padding 与寄存器 tiling 的 ARMv8 证据；本项目只借鉴机制。
- [Optimizing Winograd Convolution on ARMv8 processors](https://arxiv.org/abs/2411.16152)：证明融合 transform、手写 AArch64 与多维并行在包含飞腾 2000+ 的平台上有潜力；但本项目当前头部 shape 为 stride2/1×1，只借鉴“融合+分块+微架构实测”方法，不外推论文倍率。
- [The Indirect Convolution Algorithm](https://arxiv.org/abs/1907.02129)：作为无需 im2col 的边界后备，但必须计入指针表成本。
- [XNNPACK](https://github.com/google/XNNPACK)：其卷积使用 indirection 基础设施；高分辨率 indirection buffer 的空间与构造开销证明不能忽略。
- [Arm Compute Library](https://github.com/ARM-software/computelibrary)：同时保留 direct、GEMM、Winograd 和 indirect-GEMM，说明算法应按 shape 选择而非全局替换。
- [AAPCS64](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst)：明确 `v8–v15` 为 callee-saved，是不用普通 C++ `noinline` 包装热 kernel、而使用显式 clobber 单体 thunk 的 ABI 依据。
- [Arm Software Optimization Guide](https://documentation-service.arm.com/static/61c2fb9eb691546d37bd2c05)：用于约束 AArch64 指令吞吐、寄存器和反汇编审计。

外部资料只决定候选机制和风险清单；所有收益结论只认飞腾主机上的逐位正确、同口径配对数据。
