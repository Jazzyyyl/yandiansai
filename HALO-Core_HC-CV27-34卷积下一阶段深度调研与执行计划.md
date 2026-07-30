# HALO-Core HC-CV27–34：卷积下一阶段深度调研与执行计划

## Material Passport

- Origin Skill: `academic-research-suite / deep-research + experiment-agent`
- Origin Date: `2026-07-29`
- Parent: `HC-CV24 a0_b1_c1`（当前正式终版）
- NCNN frozen base commit: `56775de50990ab7f16627efdcf5529b49541206f`
- External-source snapshot: NCNN upstream `a4d2ea1d4422c9e849f166fd7a4aefb52f942f6a`
- Verification Status: `LOCAL-EVIDENCE-VERIFIED + SOURCE-VERIFIED`
- Confidence: `HIGH`（瓶颈定位），`MEDIUM`（实际收益区间）
- Scope: 只做 HALO-Core 飞腾 CPU 推理实验；不制作 PPT，不启动新的训练路线

## 0. 执行结论

下一轮不应继续盲调 3×3 内核的 unroll、预取距离或全局线程数。当前最值得攻坚的是首层 `conv_1: 640×640×3 → 320×320×16, 3×3/s2` 的三个结构性浪费：

1. **并行任务不足**：卷积只有 `2` 个输出 pack 任务，8 核中最多 2 核做主要计算；显式 padding 也只有 `3` 个通道任务。
2. **显式 padding 搬运**：每帧先把 `640×640×3` FP16 输入复制成 `642×642×3`，逻辑读写至少 `4.702 MiB`；但该 stride-2 层真正涉及零填充的输出点只有 `639/102400 = 0.624%`。
3. **输出反复读写**：现有内核先写 bias，再对 3 个输入通道逐次读回/写回输出；静态逻辑输出流量为 `21.875 MiB/帧`，最终结果本身只有 `3.125 MiB`。

因此主路线确定为：

> **精确空间行分块/L2 阻塞 → 隐式边界、取消整图 padding → 两种数据流微内核竞赛 → conv2/conv7 泛化。**

其中数据流微内核不是把旧的 direct-3×3 补丁原样重跑，而是只在前两项成立后比较：

- `C-DUAL`：同时计算两个输出 pack，复用输入加载；
- `C-WR3`：3 输出点展开、27 个权重向量常驻寄存器、跨 q 累加后只写一次。

二者因寄存器约束互斥，只选更快的一条，不叠加。

## 1. 当前事实基线

### 1.1 统一测速口径

| 指标 | 当前值 | 用途 |
|---|---:|---|
| HC-CV24 release mean | `27.258033 ms` | 预算锚点，不可跨天直接拿来宣称候选收益 |
| HC-CV24 release CV | `0.0511%` | 当前稳定性参考 |
| HC-CV25 profile network | `29.0518 ms` | 插桩诊断分母，不与 release 直接相减申报贡献 |
| Convolution | `19.920367 ms / 68.568%` | profile 网络中的最大类目 |
| Swish | `2.978 ms / 10.251%` | 卷积之外的独立互补路线 |
| Concat | `1.5145 ms / 5.213%` | 本轮冻结 |
| Slice | `0.6201 ms / 2.134%` | 本轮冻结 |

正式性能结论仍使用同一轮、同一主机、同一输入、交替顺序的 `P/C0/Candidate` 配对差，不把 `27.258033 ms` 与未来某次孤立均值直接比较。

### 1.2 当前卷积热点

| 层 | 当前 profile mean | 形状 | 内核/任务特征 | 本轮动作 |
|---|---:|---|---|---|
| `conv_1` | `2.060900 ms` | `640²×3 → 320²×16`, 3×3/s2 | pack1→8，输出 pack=`2` | **P0 主攻** |
| `conv_2` | `1.413400 ms` | `320²×16 → 160²×32`, 3×3/s2 | pack8，输出 pack=`4` | P1 泛化空间调度+no-pad |
| `conv_7` | `1.338900 ms` | `160²×64 → 80²×64`, 3×3/s2 | pack8，输出 pack=`8` | P1 只做 no-pad |
| `conv_6` | `0.999133 ms` | `160²×48 → 160²×64`, 1×1 | 已在 HC-CV19/23 路线覆盖 | 冻结 |
| `conv_4` | `0.908767 ms` | `160²×16 → 160²×8`, 3×3/s1 | Winograd63，非当前 direct 内核 | 暂缓 |
| `conv_44` | `0.863900 ms` | mixed INT8 边界 | 与 FP16 direct 路线不同 | 另立路线 |
| `conv_12` | `0.672933 ms` | `80²×128 → 40²×128`, 3×3/s2 | SGEMM/更高通道 | P2 才评估 |

`conv_1+conv_2+conv_7` 已占插桩网络约 `16.57%`；首层一层约占插桩网络 `7.09%`。即使把首层整层完全消除，插桩口径的 Amdahl 上限也只有约 `1.076×`，所以本轮必须追求可组合、可泛化的机制，而不是只报一个微基准倍率。

## 2. 已定位的根因

### 2.1 线程扩展证据

历史 exact-shape 线程矩阵使用同一内核与 `threads={1,2,4,8}`：

| 形状 | t1 | t2 | t4 | t8 | 结论 |
|---|---:|---:|---:|---:|---|
| 首层 `642²×3 → 320²×16` pack1→8 | `1.610423` | `1.012910` | `0.990701` | `1.016593` ms | 2 线程后基本停滞；t8 比 t4 还慢 `2.61%` |
| `322²×16 → 160²×32` pack8 | `3.167220` | `1.709450` | `1.204390` | `1.197920` ms | 4 线程后停滞，对应 4 个输出 pack |
| `162²×64 → 80²×64` pack8 | `6.062930` | `3.093460` | `1.734460` | `1.055720` ms | 8 个输出 pack，可继续扩展到 8 核 |

这不是“全局 8 线程设置错误”，而是**单层任务维度错误**。全网仍是 8 线程最快；要改的是低输出 pack 层内部的任务分解。

### 2.2 源码执行链

当前首层路径是：

```text
640×640×3 FP16
  └─ make_padding/copy_make_border → 642×642×3   [仅 3 个通道任务]
       └─ conv3x3s2_pack1to8                    [仅 2 个输出-pack任务]
            ├─ fill bias                        [写完整输出]
            ├─ q0: load output → 9 FMLA → store
            ├─ q1: load output → 9 FMLA → store
            └─ q2: load output → 9 FMLA → store
                 └─ silu_86                     [仅 2 个通道任务]
```

项目冻结源码与 2026-07-29 检查的 NCNN 上游源码均保留这一结构：`forward_fp16sa()` 先 `make_padding()`；3×3/s2 pack1→8 内核的 OpenMP 外层只遍历 `p<outch`；padding 的 3D 路径只遍历通道 `q<outc`。

### 2.3 首层静态数据流预算

以下是源码静态逻辑字节数，不冒充 PMU/DRAM 实测：

| 项目 | 计算 | 逻辑流量/规模 |
|---|---|---:|
| 原输入 | `640×640×3×2 B` | `2.343750 MiB` |
| padded 输入 | `642×642×3×2 B` | `2.358421 MiB` |
| padding 最低读+写 | 原输入读 + padded 写 | `4.702171 MiB` |
| 最终卷积输出 | `320×320×16×2 B` | `3.125000 MiB` |
| 当前 bias+3 次 q 读写 | `1 write + 3×(read+write)` | `21.875000 MiB` |
| 单写数据流可消除 | 当前减最终单写 | `18.750000 MiB` |
| 当前两输出 pack 重复输入加载 | 按现有 4 点 lane-load 汇编计数 | `7.910156 MiB` |
| 双输出 pack 可静态消除 | 输入加载约减半 | `3.955078 MiB` |
| 真正边界输出点 | 顶行 320 + 左列其余 319 | `639 / 102400 = 0.6240%` |
| 首层权重 | `16×3×3×3×2 B` | `864 B`；每输出 pack `432 B` |

对于 `pad=1, k=3, stride=2, input=640`，最后一个输出点只读到原图索引 `637..639`，底部和右侧 padding 实际没有被用到；只有第一输出行和第一输出列需要零边界处理。因而“整图复制到 642²”与实际边界工作量极不匹配。

### 2.4 飞腾主机约束

远端实机为 Phytium D3000 EN8-C：8 个物理核、无 SMT、最高 2.5 GHz，支持 `fphp/asimdhp`，不支持 SVE；编译器为 GCC/G++ 9.3.0。缓存拓扑为：

- 每核 `64 KiB L1D + 512 KiB L2`；
- CPU0–3 共享一个 `4 MiB L3`，CPU4–7 共享另一个 `4 MiB L3`；
- CPU0–7 共享 `8 MiB L4`。

这使“连续行 stripe + 静态任务”比随机切片更合理：每个核心处理连续输入行，尽量把单 stripe 工作集压进私有 L2；相邻 stripe 留在同一 4 核 L3 簇。该映射仍只是设计假设，必须由 HC-CV28 的 task→CPU 记录验证，不能假定 libgomp 一定按 CPU 编号放置线程。

## 3. 对历史 direct-3×3 负结果的重新解释

历史记录必须保留，但不能把不同实现机制混成一个结论。

| 历史阶段 | 首层实现 | 结果 | 能证明什么 |
|---|---|---|---|
| direct3x3s2 微基准 | `collapse(output_pack, output_row)` 空间并行；输出 tile 内 q 累加 | `0.8505 → 0.2699 ms`, `3.1516×`；中间数值非 exact | 证明空间并行存在很大速度潜力；不能作为可部署贡献 |
| 正式 NCNN 接入补丁 | 又退回 `parallel for p<outch`，首层仍只有 2 个任务；仍使用 padded 输入 | pack1→8-only 整网 `0.9906×` | 证明那一版接入失败；没有验证精确空间调度，也没有验证 no-pad |
| HC-CV26 conv→SiLU 融合 | 卷积和 SiLU 都仍只有 2 个任务 | 仅节省 `0.073767 ms`，DROP | 证明消除一次 store/load 不足以抵消激活计算；再次指向任务粒度 |

因此，本轮不是无新变量复测：

- 保留 NCNN 原有 lane-FMLA 顺序，解决旧微基准的非 exact 问题；
- 把空间任务分解真正接入正式路径，解决旧正式补丁遗漏空间并行的问题；
- 首次取消首层整图 materialized padding；
- 若重启 q-inner 数据流，只允许使用“权重常驻 U3 + 无 spill”新实现，不复用旧版每个输出 tile 重载权重/`dup` 的实现。

## 4. 外部一手资料如何映射到本项目

| 一手来源 | 可采用结论 | 对 HALO-Core 的限制 |
|---|---|---|
| NCNN 冻结上游源码 | 当前上游仍先 materialize padding，并按输出通道/pack 并行 direct kernel | 源码事实，可直接映射 |
| Mannino et al., IEEE Access 2023 | 初始高空间层适合按输出高度 `Ho` 或 `Ho+Co` 并行；GCC 下应逐层选择并配合 tiling | 论文硬件主要是 x86；只能迁移机制，不能迁移倍率 |
| Zhang et al., ICML 2018 | 高性能 direct conv 的关键是无额外中间内存、输出寄存器复用、cache/register blocking | 数据布局不同；必须在 NCNN pack8 上重做 |
| Georganas et al., SC 2018 | microkernel 需要让输出在寄存器中跨输入通道复用，并围绕寄存器容量做 blocking | 论文是 x86 SIMD；只采用数据流思想 |
| Dukhan, Indirect Convolution 2019 | 指针间接层可避免 im2col，并用零向量表达 padding；小输出通道可能受益 | 其优势依赖布局；当前 NCNN pack/NCHW 风格可能被指针开销抵消，列为 P2 |
| Arm A64/Neon 官方资料 | AArch64 有 32 个 128-bit FP/SIMD 寄存器；寄存器过量会导致 GCC spill，必须查反汇编 | 直接约束 U3 微内核设计 |

证据与建议分离如下：

- **已证实事实**：任务数 2/3、线程扩展停滞、padding/输出逻辑字节数、旧微基准和正式接入的实现差异。
- **工程推断**：空间行分块与 no-pad 能在正式路径形成显著净收益。
- **待实验假设**：`C-WR3` 会优于 `C-DUAL`；任何收益区间都不是现有结果。

## 5. 候选排序

| 排名 | 候选 | 潜力 | 证据强度 | 正确性风险 | 工程风险 | 决策 |
|---:|---|---|---|---|---|---|
| 1 | `Ho` 空间分块 + L2 row tiling | 高 | 很高 | 低 | 中 | **立即执行** |
| 2 | conv1 implicit padding/no-copy | 高 | 高 | 中 | 中 | **立即执行并做 2×2 归因** |
| 3 | `C-WR3` 权重常驻 U3 单写内核 | 中高 | 中 | 中 | 高 | A+B 通过后竞赛 |
| 4 | `C-DUAL` 双输出 pack 输入复用 | 中 | 中高；HC-CV03 同类思想曾成功 | 低 | 中 | 作为低风险竞赛分支 |
| 5 | conv2 空间调度 + conv2/7 no-pad | 中 | 高 | 中 | 中 | conv1 通过后逐层泛化 |
| 6 | indirect/implicit-GEMM | 中低 | 文献高、本机低 | 中 | 高 | 仅在 direct 路线止损后 |
| 7 | Winograd/全库/全局 affinity/盲目 unroll | 低 | 本地负结果充分 | 不一 | 高 | 本轮不做 |

## 6. 分阶段实验设计

### HC-CV27-SILU86-SPATIAL：保留既定互补路线

该 ID 已在 HC-CV26 前注册，不改名、不并入卷积贡献：

- 图仍保留 `conv_1 → silu_86`；
- 只把 `320×320×16` SiLU 空间域拆成至少 8 个静态任务；
- FP16 `exp/div` 和逐元素顺序不变；
- 目的既是争取独立收益，也是低成本验证“2 个 channel task 是首层瓶颈”的假设。

它可以与卷积开发并行准备，但台账和性能归因独立。

### HC-CV28-CONV1-PHASE-TRACE：先量准，不申报贡献

在 release-equivalent 诊断构建中只增加最外层计时与 hit counter：

1. `make_padding` wall time；
2. `top_blob.create` wall time；
3. direct pack1→8 kernel wall time；
4. `conv_1` 整层 wall time；
5. OpenMP task→CPU 记录（只采少量帧）；
6. conv1 padding call/hit、direct branch hit。

不在热循环内逐 FMLA 计时，不用插桩数据申报 release 加速。该实验用于把目前约 `2.0609 - 0.9933 ≈ 1.0676 ms` 的跨构建残差拆开；这个残差当前只能叫诊断线索，不能直接叫 padding 耗时。

### HC-CV29-CONV1-HO16：精确空间行分块

唯一变量 A：首层 direct 内核由 `p<2` 并行改成 `16` 个连续输出行 stripe；每个 stripe 处理 `20` 个输出行，并在 stripe 内依次处理两个输出 pack。

关键约束：

- 仍在 padded `642×642×3` 输入上运行，padding 完全冻结；
- 每个输出元素仍按 `q0→q1→q2`、每个 q 内 `k00→…→k22` 的顺序执行；
- 每个 stripe 先填自己的 bias 区域，再执行 q 循环；
- 16 个等量任务由 8 核各处理两个任务，无输出重叠和 false sharing；
- 20 行 stripe 的“一个输出 pack + 所需 41 输入行”静态工作集约 `0.248 MiB`，为 512 KiB L2 留出缓存关联、栈和代码空间；
- 生产路径只对 exact shape/参数启用，其他层逐字节走父路径。

这一步只改变调度与空间阻塞，不改微内核算术，不叠加 no-pad。

### HC-CV30-CONV1-IMPLICIT-PAD：取消 materialized padding

唯一变量 B：对 exact shape 直接从 `640×640×3` 原输入计算 `320×320×16`，不创建 `642×642×3` workspace。

实现划分：

- 热区：`oy>=1 && ox>=1`，共 `319×319=101761` 点，无边界分支；
- 冷区：顶行和左列共 `639` 点，使用独立 exact border kernel；
- 底/右 pad 对该偶数输入 stride-2 层不可达，不做无效工作；
- 输出维度计算仍由冻结参数校验；shape、pad、stride、dilation、输入/输出 pack 任一不符立即走父路径；
- 候选命中时 `conv_1 make_padding hit=0`，其他所有层的 padding 命中数不变。

### HC-CV30-FACTORIAL：A/B 2×2 贡献拆分

在同一 dispatcher 二进制中预热前解析模式，正式测四个组合：

| 模式 | A: Ho16 | B: no-pad | 用途 |
|---|---:|---:|---|
| `a0_b0` | 0 | 0 | 新脚手 control |
| `a1_b0` | 1 | 0 | 空间调度主效应 |
| `a0_b1` | 0 | 1 | no-pad 主效应 |
| `a1_b1` | 1 | 1 | foundation 候选及交互 |

报告：A 主效应、B 主效应、`A×B` 交互、四组合相对冻结 P 的净效应。即便只有组合通过，也不得把全部组合收益重复分配给 A 和 B。

### HC-CV31-CONV1-DATAFLOW：两个互斥微内核竞赛

父版本固定为 `a1_b1`，比较：

#### C-DUAL：双输出 pack 复用

- q 仍在外层；
- 同一组输入 lane load 同时更新 p0/p1 两组累加器；
- 每 q 保留现有输出 load/store；
- 预计静态消除约 `3.955 MiB` 重复输入加载；
- 每 q 只需 18 个权重向量，配合分批复用输入寄存器，寄存器压力可控。

#### C-WR3：27 权重常驻、3 输出点展开

- 一个输出 pack 的 `3 input channels × 9 kernel positions = 27` 个权重向量常驻 Neon 寄存器；
- 以 3 个输出点为一组：3 个累加器 + 1 个输入向量 + 27 个权重向量，保留一个寄存器余量；
- 3 个输出点 stride-2 只覆盖 7 个 FP16 输入位置，一个 128-bit load 足够；
- 累加器从 bias 开始，严格执行父版相同的 27 个 FP16 FMLA 顺序，最后一次性写出；
- 目标静态消除 `18.750 MiB` 输出读写，同时避免旧 q-inner 内核“每个小 tile 重载 27 权重向量”的代价；
- 热循环禁止 `dup`，禁止 vector stack spill；反汇编应能数到每 3 输出点 `81` 个 lane-FMLA 和一次 3-vector store。

`C-DUAL` 与 `C-WR3` 不组合：双输出需要两组累加器和两套权重，无法同时满足 27 权重常驻的寄存器约束。二者用三路 Latin 配对选择赢家；若都不达门，则 foundation `a1_b1` 保留。

### HC-CV32-CONV1-FINAL：正式门禁

候选为 `a1_b1 + Cwinner`，若 C 分支均失败则候选就是 `a1_b1`。执行完整 fixed-100、三视频部署门禁和复现封存；只有这一步可成为新的正式父版。

### HC-CV33-DIRECT-S2-GENERALIZE：逐层泛化

只在 conv1 正收益后进行，每层单独建档：

1. `conv_2`：4 个输出 pack，先加空间 row tile，再独立加 no-pad，做 2×2 归因；
2. `conv_7`：已有 8 个输出 pack，只测 no-pad；
3. `conv_12/conv_22`：只有前两层结果显示 padding 占比可泛化时才做，且需针对 SGEMM/高通道路径重新设计，不能直接套 direct 内核。

### HC-CV34-COMBO：卷积与 SiLU 留一法

仅当 HC-CV27 与 HC-CV32 都 KEEP 时测：

- parent；
- conv-only；
- SiLU-only；
- conv+SiLU。

用完整 `2²` 组合和 leave-one-out 报告各自条件贡献与交互，不把两项孤立收益直接相加。

## 7. 收益预算与目标

下表是预注册工程预算，不是已取得结果：

| 机制 | 预算区间 | 依据 | 置信度 |
|---|---:|---|---|
| Ho16 空间调度/L2 阻塞 | `0.35–0.60 ms` | t1/t2 扩展拟合、旧空间微基准；正式 exact 实现尚未测 | 中高 |
| no-pad | `0.20–0.60 ms` | `4.702 MiB` 搬运、仅 0.624% 边界；当前 padding 精确 wall 尚未拆出 | 中 |
| A+B foundation | `0.55–0.95 ms` | 两机制可能正交，也可能因 cache 产生交互 | 中 |
| C-DUAL 增量 | `0.05–0.20 ms` | 静态少约 `3.955 MiB` 输入 loads | 中低 |
| C-WR3 增量 | `0.10–0.35 ms` | 静态少约 `18.750 MiB` 输出 round-trip，但寄存器风险高 | 中低 |
| conv1 最终 | `0.65–1.10 ms` | foundation + 一个数据流赢家，禁止简单相加 | 中 |
| conv2/conv7 泛化 | 追加 `0.20–0.50 ms` | 线程矩阵与 padding 规模支持，尚无正式实现 | 中低 |
| HC-CV27 SiLU | 独立 `0.20–0.50 ms` | 2-task 瓶颈明确，exp/div 仍在 | 中 |

以 `27.258033 ms` 仅作预算换算：

- 保守目标：净省 `0.60 ms`，约 `26.658 ms`、`1.0225×`；
- 主目标：净省 `1.00 ms`，约 `26.258 ms`、`1.0381×`；
- 延伸目标：卷积泛化与 SiLU 都通过后净省 `1.50 ms`，约 `25.758 ms`、`1.0582×`。

这些数值只有在同一轮配对门禁复现后才能转成“成果”。

## 8. 正确性、测速与晋级门禁

### 8.1 三层对照

- `P`：冻结的 HC-CV24 正式二进制与图；
- `C0`：新 dispatcher 二进制运行父路径；
- `C1...`：同一新二进制选择候选路径。

`C0` 相对 P 的配对中位回退必须 `≤0.10 ms`；否则先修脚手中性，不能把脚手回退算给算法。

### 8.2 正确性门禁

每个单因子、组合和数据流候选都必须完成：

1. 七种常量填充：`-1/-0.25/-0/+0/+0.01337/+0.25/+1`；
2. 100 个真实输入的 `conv_1` 原始输出字节流；
3. 100 个真实输入的 `blob2` 与最终 `out0`；
4. `cmp`、SHA-256、元素数与 metadata 全部一致；
5. 所有 2×2 组合均比较，不只比较最终赢家。

任一 byte 不同立即 `DROP_CORRECTNESS`。由于目标是 byte-exact runtime，正确性通过后不重复跑 COCO 精度评估。

### 8.3 静态与命中门禁

- exact shape 分支每帧只命中 `conv_1` 一次；
- 非目标层输出与 branch hit 全部不变；
- Ho16 诊断至少观察到 8 个 CPU 执行 stripe task；
- no-pad 候选的 conv1 padding hit 为 0；
- C-WR3 热循环无 vector stack spill、无 `dup`，FMLA/store 数符合预期；
- 所有 patch、构建命令、二进制、param/bin、输入均记录 SHA-256。

### 8.4 分级性能门禁

#### 快速 screen（只决定是否继续）

- kernel/block 至少节省 `0.15 ms`；
- 3 个交替小块至少 `2/3` 获胜；
- p95 不出现明确回退；
- screen 结果不能申报最终贡献。

#### 单因素正式 KEEP

- fixed-100，9 次独立进程重启；
- 配对中位节省 `≥0.30 ms`；
- 20% 截尾均值节省 `≥0.30 ms`；
- 至少 `8/9` 获胜；
- control/candidate CV 均 `≤1.5%`；
- `median(p95_control-p95_candidate) ≥0`。

#### A+B foundation KEEP

- `a1_b1` 相对 `a0_b0` 的配对中位与截尾均值均 `≥0.50 ms`；
- 至少 `8/9` 获胜；
- A、B 主效应和交互完整报告；
- 任一因子若孤立不达 `0.30 ms`，不得宣称 standalone KEEP，但可在组合通过时报告其条件效应。

#### 数据流赢家

- 相对 foundation 的配对中位和截尾均值增量均 `≥0.15 ms`；
- 至少 `7/9` 增量获胜；
- 最终组合相对 `a0_b0` 的配对中位和截尾均值均 `≥0.60 ms`；
- 若 C 分支未达增量门，直接保留 foundation，不因“均值方向为正”强行叠加。

### 8.5 正式运行环境

- `threads=8`，`taskset -c 0-7`，packing=1，precision=default；
- fixed 100 个真实视频张量，warmup=10；
- 9 次独立进程重启，Latin/平衡交替顺序；
- governor=`performance`；温度 `<75°C`；配对块内温差 `≤5°C`；
- 测量前 CPU0–7 busy `≤20%`；异常使整块无效，不只删除慢样本；
- 保存 mean/p50/p95/min/max、顺序、温度、load、进程快照。

### 8.6 完整视频门禁

只有 HC-CV32 fixed-100 KEEP 才运行三段完整视频：

- `hanoi_traffic`、`north_beach_roundabout`、`slovenska_street`；
- P/Candidate 各 3 次独立重启并交替顺序；
- 所有帧完整、输出一致；
- 加权 inference mean 至少节省 `0.15 ms/frame`；
- 每场景 `3/3` 获胜，inference p95 不回退；
- complete-pipeline mean 不回退，p95 回退不超过 `0.5%`；
- 重启 CV `≤2%`。

## 9. 48 小时 CPU 攻坚排程

本路线不占用四卡训练时间；GPU 主机保持既有训练计划，飞腾主机完成 runtime 开发与实测。

| 时间窗 | 工作 | 退出条件 |
|---|---|---|
| `T+0–2h` | 冻结父版、protocol、源码树、HC-CV28 phase trace | padding/kernel/整层计时和 hit 完整 |
| `T+2–7h` | HC-CV29 Ho16 实现、exact 检查、反汇编、screen | block ≥0.15 ms 且 2/3；否则分析任务/缓存记录 |
| `T+7–14h` | HC-CV30 no-pad 热区+边界、四组合正确性 | 8 组合输出流（含 P/C0）全部 exact |
| `T+14–20h` | A/B 2×2 五块预筛和效应分析 | foundation 达候选门，否则停止数据流微内核 |
| `T+20–30h` | C-DUAL 与 C-WR3 实现竞赛 | 正确性、spill、hit、快速 screen |
| `T+30–36h` | foundation/赢家 fixed-100 九轮正式测量 | 预注册门禁给出唯一 KEEP/DROP |
| `T+36–42h` | 仅 KEEP：三完整视频；同时准备 HC-CV33 conv2 | 视频门通过才升级父版 |
| `T+42–46h` | 仅父版升级后：conv2 schedule/no-pad、conv7 no-pad 快筛 | 每层单独记录，不污染 conv1 贡献 |
| `T+46–48h` | 汇总、台账、patch、复现、SHA-256、本地复核 | 证据包可从 frozen base 重建 |

HC-CV27 SiLU 空间化可在源码等待/冷却窗口运行，但它的正式测量不得与卷积候选同时占用飞腾主机。

## 10. 强制优化记录

每个 ID 无论 KEEP、DROP、INVALID 都创建独立目录，至少包含：

```text
protocol.json
README.md / RESULT.md
source.patch
compile_commands.json
graph_or_dispatch_manifest.json
correctness/*.sha256
disassembly/
raw/fixed100/*.json
paired.csv
summary.json
system_state.jsonl
reproduce.sh
sha256sum.txt
```

台账必填字段：

- `experiment_id / parent_id / only_change`；
- 机制假设和静态预算；
- P/C0/Candidate 的 binary、graph、model、input hash；
- 中间 blob 与 out0 正确性；
- 普通均值、中位、20% 截尾、胜场、CV、p50、p95；
- 主效应、交互、leave-one-out；
- 失败原因与停止规则；
- 唯一决策：`KEEP_FINAL / DROP_CORRECTNESS / DROP_BELOW_THRESHOLD / DROP_STABILITY / DROP_DEPLOYMENT / DROP_IMPLEMENTATION / INVALID_RETRY_NEW_ID`。

禁止事项：

- 不覆盖失败实验；
- 不删除慢样本，只能按预注册规则使整个配对块无效；
- 不把 profile 层耗时当 release 贡献；
- 不把微基准倍率当整网加速；
- 不把交互收益重复分配给多个优化项。

## 11. 反方审查与止损

| 最强反对意见 | 如何验证 | 止损 |
|---|---|---|
| 首层可能已受内存带宽限制，多核只会争用带宽 | Ho16 的 1/2/4/8 层级强扩展与 task trace | t2→t8 block 改善 `<0.15 ms` 即不继续微内核 |
| `1.0676 ms` 残差不全是 padding | HC-CV28 独立计 `make_padding/create/kernel` | 不用残差申报；以实测 padding wall 重算预算 |
| no-pad 边界分支会抵消复制收益 | 热区/冷区完全分离，热循环无边界 branch | no-pad 单项 `<0.15 ms` 且组合无交互则 DROP |
| 旧 direct3×3 正式接入已失败 | 新实现必须证明 Ho task hit、no-pad hit、精确中间输出 | 若仍只有 p-task 或无 branch hit，判 INVALID 而非性能失败 |
| C-WR3 寄存器耗尽 | 反汇编检查 stack vector load/store 与热循环指令计数 | 任一热循环 spill 先修；两版仍 spill 则 DROP_IMPLEMENTATION |
| 论文结论来自不同 CPU/布局 | 所有外部结论只做机制假设，最终只认飞腾配对实验 | 不引用论文倍率预测本机收益 |
| 16 stripe 任务开销过大 | 同一二进制快速 screen 与 kernel wall | 不临时扫大量 tile；失败后另立 ID 比较 8 stripe |
| 双输出和单写不能兼得 | 明确设为互斥竞赛 | 只选赢家，不制造寄存器过载组合 |

## 12. 本轮明确不做

- 全局线程数或 `GOMP_CPU_AFFINITY`：全网 8 线程已最优，HC-RT8 affinity 候选曾因速度/稳定性 DROP。
- 继续扫描 `tile{2,4,6,8}×unroll{1,2,4}`：HC-CV23 的 12 点有界搜索已全部不优于 `t6_u1`。
- ACL/OpenBLAS/AOR 全替换：本机已有完整负证据，且不匹配当前 narrow direct 热点。
- 原样重跑旧 q-inner direct3×3：旧正式接入失败；只有“权重常驻 U3 + Ho/no-pad foundation”才是新变量。
- Winograd 泛化：它只适用于 stride-1，且现有 blocked-local 集成整网仅 `1.0064×`。
- 预处理/YUV→首层融合：HC-CV11 为 `7.685110 ms vs 1.600786 ms`，速度和正确性均失败。
- 近似 SiLU、近似 exp、改变 FP16 累加顺序：与 byte-exact 目标冲突。
- 新剪枝/QAT：当前问题是 runtime 任务与数据流，且会消耗 48 小时训练和重新做精度归因。

## 13. 主要来源

### 项目内证据

- `HALO-Core_卷积优化证据/HC-CV25-CURRENT-FINAL-PROFILE-R1/HC-CV25-SUMMARY-R1.json`
- `HALO-Core_卷积优化证据/HC-CV25-CURRENT-FINAL-PROFILE-R1/HC-CV25-CURRENT-LAYER-PROFILE-R1.csv`
- `HALO-Core_卷积优化证据/HC-CV26-CONV1-SILU86-R4/RESULT.md`
- `HALO-Core_卷积优化证据/HC-CV16/HC-CV16-BRANCH-HITS-R1.csv`
- 飞腾远端：`/home/thtf/phytium_vision_turbo/docs/report/ncnn_conv_exact_thread_matrix.md`
- 飞腾远端：`/home/thtf/phytium_vision_turbo/docs/report/ncnn_direct3x3s2_{microbench,gate,split_gate_summary}.md`
- 旧微基准源码：`01源代码/源代码材料_YOLO11n飞腾CPU高效推理/02_优化版本源代码/src/ncnn/ncnn_direct3x3s2_microbench.cpp`
- 旧正式补丁生成器：`01源代码/源代码材料_YOLO11n飞腾CPU高效推理/02_优化版本源代码/src/analysis/patch_ncnn_direct3x3s2_candidate.py`

### 外部一手来源

- [NCNN `forward_fp16sa`：先 make_padding，再分派卷积内核](https://raw.githubusercontent.com/Tencent/ncnn/a4d2ea1d4422c9e849f166fd7a4aefb52f942f6a/src/layer/arm/convolution_arm_asimdhp.cpp)
- [NCNN 3×3/s2 pack1→8：按输出 pack 并行、bias fill、按 q 回写](https://raw.githubusercontent.com/Tencent/ncnn/a4d2ea1d4422c9e849f166fd7a4aefb52f942f6a/src/layer/arm/convolution_3x3_pack1to8_fp16s.h)
- [NCNN padding：3D 路径按通道并行并复制整图](https://raw.githubusercontent.com/Tencent/ncnn/a4d2ea1d4422c9e849f166fd7a4aefb52f942f6a/src/layer/padding.cpp)
- [NCNN Swish FP16：按通道并行](https://raw.githubusercontent.com/Tencent/ncnn/a4d2ea1d4422c9e849f166fd7a4aefb52f942f6a/src/layer/arm/swish_arm_asimdhp.cpp)
- [Mannino et al., Analysis and Optimization of Direct Convolution Execution on Multi-Core Processors](https://doi.org/10.1109/ACCESS.2023.3283312)
- [Zhang et al., High Performance Zero-Memory Overhead Direct Convolutions](https://proceedings.mlr.press/v80/zhang18d.html)
- [Georganas et al., Anatomy of High-Performance Deep Learning Convolutions on SIMD Architectures](https://arxiv.org/abs/1808.05567)
- [Dukhan, The Indirect Convolution Algorithm](https://arxiv.org/abs/1907.02129)
- [Arm：AArch64 FP/SIMD 寄存器说明](https://developer.arm.com/documentation/102374/0103/Registers-in-AArch64---general-purpose-registers)
- [Arm：Neon 优化与寄存器 spill 检查建议](https://developer.arm.com/community/arm-community-blogs/b/operating-systems-blog/posts/arm-Neon-optimization)

## 14. 成功定义

本轮成功不是“首层微基准更快”，而是同时满足：

1. 空间任务确实覆盖 8 核，padding 确实从首层消失；
2. `conv_1` 中间输出、`blob2`、`out0` 在所有输入上 byte-identical；
3. A、B、数据流赢家的单项与交互贡献都可量化；
4. fixed-100 的中位、截尾、胜场、CV、p95 全过门；
5. 三段完整视频逐场景受益且完整管线不回退；
6. 每个失败分支也保留 patch、原始数据和唯一停止结论；
7. 可从 frozen NCNN base + HC-CV24 patch + 本轮 patch 重建所有二进制和结果。
