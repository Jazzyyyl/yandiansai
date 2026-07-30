# HALO-Core HC-CV26：`conv_1 → silu_86` 精确融合执行计划

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-29
- Verification Status: UNVERIFIED / PREREGISTERED PLAN
- Version Label: HC-CV26-PLAN-R1
- Intended Parent: HC-CV24 `a0_b1_c1`
- Diagnostic Basis: HC-CV25-CURRENT-FINAL-PROFILE-R1

## 0. 执行决策

下一个正式优化实验编号定为 `HC-CV26-CONV1-SILU86-R1`。本轮只验证一个变量：

> 在当前首层 `3×3 stride=2, pack1→pack8, 3→16` 直接卷积的最后一个输入通道累加后，对已经具有 FP16 语义的寄存器结果执行与独立 `Swish_arm::forward_inplace_fp16sa` 相同的精确 SiLU，然后只写回一次最终激活结果。

本轮不修改卷积数学、padding、线程切分、编译选项、量化尺度、其他 SiLU 层或模型权重。如果需要改线程切分，必须登记为新的 `HC-CV27-SILU86-SPATIAL`，不得并入 HC-CV26 伪装成一项贡献。

## 1. 实验依据

### 1.1 当前热点

HC-CV25 在当前冻结的 HC-CV24 `a0_b1_c1` 上重新剖析得到：

| 项目 | 当前耗时 | 占 profile network |
|---|---:|---:|
| `conv_1` | 2.060900 ms | 7.0939% |
| `silu_86` | 0.781033 ms | 2.6884% |
| `conv_1 + silu_86` | 2.841933 ms | 9.7823% |
| 全网 Swish | 2.978000 ms | 10.2507% |

- 无插桩 release control：`27.258033 ms/frame`，三次进程 CV `0.0511%`。
- 插桩 network wall：`29.051800 ms/frame`，逐层覆盖率 `90.7744%`。
- `silu_86` 是当前最大的独立 Swish，但 `0.781033 ms` 只是诊断预算，不是可直接申报的收益。

### 1.2 实际代码路径

飞腾主机上当前终版源码已确认走以下路径：

1. 图中 `conv_1` 为 `3×3, stride=2, pad=1, 3→16`，输出 `320×320×16`。
2. NCNN 类型为 `elempack=1 → out_elempack=8`。
3. 实际微核为 `conv3x3s2_pack1to8_fp16sa_neon`，位于 `src/layer/arm/convolution_3x3_pack1to8_fp16s.h`。
4. 微核外层 OpenMP 只按 `outch` 并行；此层 `outch=2`，因此 8 核上只有 2 个卷积任务。
5. 每个输出元素按 `inch=3` 做三轮 `q` 累加；只有 `q==inch-1` 的结果允许进入 SiLU。
6. `outw=320` 被 4 整除，候选精确形状只会命中现有的 4-pixel 主循环，2-pixel/1-pixel tail 不应被改动。
7. 独立 `silu_86` 同样按 `channels=2` 并行，因此也只产生 2 个 OpenMP 任务。

### 1.3 可消除的数据搬运

`silu_86` 输出张量大小为：

`320 × 320 × 16 × 2 bytes = 3,276,800 bytes = 3.125 MiB`。

当前路径是：卷积写回 3.125 MiB 原始结果 → Swish 读取 3.125 MiB → Swish 写回 3.125 MiB。融合后卷积直接写最终激活值，因此理论上减少：

- 3.125 MiB 中间结果的再读取；
- 3.125 MiB 中间结果的额外写回；
- 一次独立 Swish 层调度和一次 OpenMP region。

SiLU 的 `exp/div` 数学运算仍然存在，所以不得把 `0.781033 ms` 当成保证收益。

## 2. 研究问题与预注册假设

### 2.1 研究问题

在不改变 HC-CV24 任何输出字节的前提下，将 `silu_86` 融入 `conv_1` 最后一轮 FP16 累加的 store epilogue，能否在飞腾 D3000 EN8-C 上稳定节省至少 `0.30 ms/frame`？

### 2.2 假设

- **H-CORRECT**：融合后的 `blob 2` 和最终 `out0` 对所有测试输入逐字节一致。
- **H-PERF**：同二进制 control 相对 fused 的 9 轮配对中位节省和 20% 截尾均值节省均不小于 `0.30 ms/frame`。
- **H-STABLE**：fused 重启均值 CV 不高于 `1.5%`，至少 `8/9` 配对获胜，p95 不回退。
- **H-DEPLOY**：通过 fixed-100 后，三段完整视频每个场景的推理均值都改善，加权推理至少节省 `0.15 ms/frame`，完整管线不回退。

## 3. 实验变量与冻结项

### 3.1 唯一自变量

`conv1_exact_silu_epilogue ∈ {0,1}`。

- `0`：当前 `conv_1` 写回 FP16，再执行独立 `silu_86`。
- `1`：仅在 `conv_1` 最后一个 `q` 的 4-pixel 主循环内做精确 SiLU，图中删除 `silu_86`。

### 3.2 必须冻结

| 类别 | 冻结内容 |
|---|---|
| 父路线 | HC-CV24 `a0_b1_c1`，B+C 保持不变，A 保持关闭 |
| 权重 | `halo_core_hc_cv24_final.ncnn.bin`，SHA-256 `256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b` |
| control param | SHA-256 `0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384` |
| 输入 | 固定 100 真实视频张量，SHA-256 `6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a` |
| runtime 底座 | base commit `56775de50990ab7f16627efdcf5529b49541206f` + HC-CV24 patch SHA-256 `ea4c0f2833a6765f08519b6216957a56f299305c740716385c7d3159733261ce` |
| 硬件 | 飞腾 D3000 EN8-C，CPU 0–7，8 线程，performance governor |
| 编译 | Release, GCC 9, `-O3 -DNDEBUG -ffast-math -fopenmp`，NCNN ARM82/FP16/INT8 选项不变 |
| 运行 | input=640，packing=1，precision=default，taskset `0-7`，warmup=10 |
| 视频 | HC-CV24 相同三场景、reader、preprocess、decode、NMS、draw、encoder |

### 3.3 本轮禁止事项

- 禁止 FastSiLU、HardSwish、LUT、FP32 SiLU 或任何近似替换。
- 禁止改变 `q=0→1→2` 累加顺序、FMLA 顺序或 bias 初始化。
- 禁止修改 padding/`copy_make_border`、卷积线程划分、空间 tile、prefetch 或 load/store opcode。
- 禁止同时融合 `silu_87/89/90`。
- 禁止用 profile 构建的时间申报正式收益。
- 禁止在看到结果后修改 KEEP 门槛或删除慢样本。

## 4. 三路对照设计

| 缩写 | runtime | graph | 用途 |
|---|---|---|---|
| `P` | 冻结 HC-CV24 二进制 | 冻结 `a0_b1_c1` | 部署父版，确认最终候选真的快于当前终版 |
| `C0` | HC-CV26 同一候选二进制 | 原 `a0_b1_c1` | 测量新源码脚手/分派开销，也是融合的同二进制 control |
| `F1` | HC-CV26 与 C0 完全相同的二进制 | 只融合 `conv_1→silu_86` | 候选路线 |

主归因是 `C0-F1`，因为两者使用同一个二进制。`P-C0` 用来防止新代码脚手将 control 本身变慢，`P-F1` 决定是否值得替换当前终版。

## 5. 实现方案

### 5.1 图改写

从当前 final param 只执行一个邻接改写：

```text
Convolution conv_1  in0 -> 1  ...
Swish       silu_86 1   -> 2
```

改为：

```text
Convolution conv_1  in0 -> 2  ... 9=7
```

图审计必须同时满足：

- 层数 `252→251`；
- blob 数 `302→301`；
- 只删除 `silu_86`；
- 只有 `conv_1` 新增 `9=7`；
- `conv_1` 输出 blob 从 `1` 改为 `2`；
- 原有 B 的 6 层精确融合和 C 的 `cat_10` 分段量化完全不变；
- model bin 不变。

改写器应复用 HC-CV24 已审计的邻接检查逻辑，如层类型、单输入/单输出、blob 衔接或既有 activation 不符，直接报错，不得生成部分改写图。

### 5.2 runtime 改动范围

原则上只允许修改：

1. `src/layer/arm/convolution_3x3_pack1to8_fp16s.h`；
2. `src/layer/arm/convolution_arm_asimdhp.cpp`中该精确形状的 dispatch/helper。

不应修改 `Convolution` 公共 ABI、模型权重加载、allocator 或其他算子。

### 5.3 精确形状 guard

本轮新增的 3×3s2 pack1→8 fused 分支只允许在 `activation_type==7` 且以下条件全部成立时命中：

- kernel `3×3`，stride `2×2`，dilation `1×1`；
- 原图 pad `1`，进入微核的 bordered input `642×642`；
- output `320×320`；
- `num_input=3`，`num_output=16`；
- `elempack=1`，`out_elempack=8`；
- FP16 storage 与 FP16 arithmetic 均已开启；
- `outw % 4 == 0`。

新的 3×3s2 pack1→8 fused 分支如命中任何其他形状，必须返回显式错误，不允许静默跳过激活。诊断构建还要单独记录该新分支的层名、形状和次数，确认只有 `conv_1`。父图中 HC-CV19 B 的六个既有 `activation_type=7` 融合层属于其他已冻结分支，不应被误报为本轮命中。

### 5.4 数值语义

当前未融合语义是：

```text
bias(fp16)
  -> q0 FP16 FMLA -> store/load fp16
  -> q1 FP16 FMLA -> store/load fp16
  -> q2 FP16 FMLA -> store fp16
  -> Swish load fp16
  -> x / (1 + exp_ps_f16(-x))
  -> store fp16
```

候选语义必须严格为：

```text
bias(fp16)
  -> q0 FP16 FMLA -> store/load fp16
  -> q1 FP16 FMLA -> store/load fp16
  -> q2 FP16 FMLA, result remains float16x8_t
  -> x / (1 + exp_ps_f16(-x))
  -> store fp16 final value
```

不允许在 q0/q1 应用 SiLU，不允许把 SiLU 提到最后一次 FMLA 之前，也不允许把累加器提升为 FP32。

### 5.5 热循环结构

- control 路径应编译为不含融合分支的专用版本，优先使用 compile-time specialization，避免在每个像素上判断 runtime bool。
- q0/q1 完整保留现有 inline assembly。
- 只为 q2 的 4-pixel 主循环建立 fused epilogue。
- q2 的 9 个 FP16 FMLA 必须保持与现有 assembly 相同的 lane 和先后顺序。
- 一次并行处理 4 个 `float16x8_t` 结果后再 store，为 `exp/div` 提供与独立 Swish 一致的多向量软件流水。
- 编译后必须审计反汇编：检查 FMLA 顺序、SiLU 位置、热循环栈 spill 和最终 store 数量。

如果无法在保持 byte-identical 的同时完成该尾声，本轮应记录 `DROP_IMPLEMENTATION`，不得退化为“卷积完整写回后再在同一层扫一遍”并仍称 store fusion。

## 6. 远程工作区与计划命令

### 6.1 路径

| 项目 | 计划路径 |
|---|---|
| 新源码树 | `/home/thtf/opt/halo_conv_20260729/HC-CV26-conv1-silu86-r1` |
| release build | `/home/thtf/opt/halo_conv_20260729/HC-CV26-conv1-silu86-r1/build-release` |
| profile build | `/home/thtf/opt/halo_conv_20260729/HC-CV26-conv1-silu86-r1/build-profile` |
| 实验脚本 | `/home/thtf/phytium_vision_turbo/scripts/conv_optimization/HC-CV26/` |
| 不可变远程输出 | `/home/thtf/phytium_vision_turbo/results/halo_conv/HC-CV26-CONV1-SILU86-R1/` |
| 本地证据 | `HALO-Core_卷积优化证据/HC-CV26-CONV1-SILU86-R1/` |

不得直接修改当前 `/home/thtf/opt/halo_conv_20260729/HC-CV24-repro-audit-r1`。新源码树必须从冻结 base commit 建立，重放 HC-CV24 patch，然后只施加 HC-CV26 增量 patch。

### 6.2 唯一总入口

计划生成后的正式命令为：

```bash
bash /home/thtf/phytium_vision_turbo/scripts/conv_optimization/HC-CV26/HC-CV26-CONV1-SILU86-R1.sh
```

脚本必须 `set -euo pipefail`，输出目录已存在时直接拒绝覆盖，并用 trap 记录 `exit_code/started_at/finished_at`。

## 7. 分阶段执行流程

### Stage A：预检与冻结

1. 校验 base commit、HC-CV24 patch、control param、model bin、fixed-100 inputs 的 SHA-256。
2. 记录主机内核、GCC/CMake/NCNN 配置、CPU governor、温度、uptime、进程快照和 CPU affinity。
3. 确认 CPU0–7、单 NUMA node、performance governor。
4. 生成 `protocol.json`，在性能数据产生前写入本文所有门槛。
5. 任一输入哈希不匹配则终止。

### Stage B：构建与静态审计

1. 构建一个无插桩 release runtime，同时运行 C0/F1。
2. 单独构建 `NCNN_BENCHMARK=ON` 的 profile runtime，不参与正式速度结论。
3. 生成 control/fused 两张图及 graph manifest。
4. 审计图层/blob 数、惟一改写、B/C 保留、bin 不变。
5. 保存 `compile_commands.json`、完整 build log、源码 patch、反汇编片段和二进制哈希。
6. 诊断构建确认新的 3×3s2 pack1→8 fused 分支只命中 `conv_1`，不将父图中既有的六个 B 融合分支计入。

### Stage C：正确性四重门禁

#### C1. 源码脚手中性

- 冻结二进制 P 与新二进制 C0 运行相同 control graph。
- 固定合成输入的 `out0` 必须 byte-identical。
- 固定 100 张量输出流必须 byte-identical。

#### C2. 被融合边界 `blob 2`

- C0 抽取 `silu_86` 后的 `blob 2`。
- F1 抽取 `conv_1` 直接产生的 `blob 2`。
- 对 100 个真实输入的完整中间张量流计算 SHA-256，两者必须相同。

#### C3. 合成值域

至少使用 `-1.0/-0.25/-0.0/+0.0/+0.01337/+0.25/+1.0` 七个常量输入，同时比较 `blob 2` 和 `out0`。该门禁主要覆盖负值、正负零、exp 分支与常用归一化范围。

#### C4. 最终输出流

- C0/F1 分别对固定 100 真实输入输出自描述 metadata + 原始 `out0` 字节流。
- `cmp` 和 SHA-256 都必须一致。
- 任一 byte 不同立即 `DROP_CORRECTNESS`，不进入正式性能测量。

### Stage D：诊断微基准

本阶段只回答机制问题，不用于申报最终加速。

1. 用 profile build 各运行 C0/F1 300 帧。
2. C0 block budget 按 `conv_1+silu_86` 计算，当前参考为 `2.841933 ms`。
3. F1 按包含激活的 `conv_1` 整层计算，确认 `silu_86` 已不存在。
4. 记录 block 变化、network wall 变化、层调用次数和 fused hit count。
5. 如 F1 block 比 C0 慢超过 `0.10 ms`，在正确性通过的前提下记录 `DROP_PROFILE_REGRESSION`，不消耗完整视频时间。

### Stage E：fixed-100 正式速度实验

#### E1. 协议

- 输入：同一 100 真实视频张量。
- 每进程 warmup 10，measurement run 1。
- `threads=8`、`taskset -c 0-7`、packing=1、precision=default。
- 测量前冷却 20 秒，每个进程间隔 2 秒。
- 每个测量进程前采样 CPU0–7 两秒；总 busy 比例必须 `≤20%`，最多等待 12 次，仍不通过则终止实验。
- governor 必须始终为 `performance`；`thermal_zone0` 必须 `<75°C`，一个 P/C0/F1 配对块内的温差必须 `≤5°C`。
- 9 次独立重启，三路使用循环 Latin order：

```text
rep1/4/7: P  -> C0 -> F1
rep2/5/8: C0 -> F1 -> P
rep3/6/9: F1 -> P  -> C0
```

每个样本保存 mean/p50/p95/min/max、进程顺序、温度、load 和当时进程快照。

#### E2. 主指标

对每一轮计算：

`d_i = mean_ms(C0_i) - mean_ms(F1_i)`。

报告：

- 配对中位节省；
- 20% 截尾均值节省；
- 普通均值节省；
- 9 轮胜场；
- 三路重启均值 CV；
- p50/p95 配对变化；
- `P-C0`中性差和 `P-F1`最终部署差。

bootstrap 置信区间可作为辅助描述，但不取代预注册的实用门槛。

本计划中 9 个配对差值的“20% 截尾均值”固定实现为：排序后去掉 1 个最小值和 1 个最大值，对中间 7 个值求均值。

#### E3. KEEP 门槛

F1 只有同时满足以下条件才进入完整视频：

1. C0/F1 字节完全一致；
2. `median(C0-F1) ≥ 0.30 ms`；
3. `20% trimmed_mean(C0-F1) ≥ 0.30 ms`；
4. F1 至少 `8/9` 配对获胜；
5. C0 和 F1 的重启均值 CV 均 `≤1.5%`；
6. `median(p95_C0-p95_F1) ≥0`；
7. C0 相对 P 的配对中位回退不超过 `0.10 ms`；
8. F1 相对 P 的中位和截尾均值节省均 `≥0.20 ms`。

如果只是均值好看但胜场、CV 或 p95 未通过，仍然 DROP。

### Stage F：完整视频部署门禁

只有 Stage E KEEP 才运行。完全复用 HC-CV24 正式视频口径：

- 场景：`hanoi_traffic`、`north_beach_roundabout`、`slovenska_street`；
- 每场景完整视频；
- P/F1 两路，3 次独立重启；
- 顺序 `P,F1 / F1,P / P,F1`；
- 读帧、YUV420p 预处理、decode、NMS、绘制、编码和 affinity 全部冻结。

部署 KEEP 门槛：

1. 所有帧完整，解码帧数一致；
2. 所有抽查/输出流保持 byte-identical；
3. 加权 inference mean 至少节省 `0.15 ms/frame`；
4. 每个场景 inference mean 均为正收益；
5. 每个场景 3/3 配对获胜；
6. 每个场景 inference p95 不回退；
7. 每个场景 complete-pipeline mean 不回退；
8. complete-pipeline p95 回退不超过 `0.5%`；
9. 重启 CV `≤2%`。

### Stage G：组合复核与封存

1. 如果 F1 通过，其父项仍是 HC-CV24 `a0_b1_c1`，并记录为新的单项优化，不重算 B/C 贡献。
2. 生成最终 incremental patch、control/fused param、model-bin 引用、二进制、编译命令、原始 JSON/CSV/log 和 summary。
3. 更新 `optimization_ledger_R3.csv`、`registry.csv`和 `执行日志.md`；无论 KEEP 还是 DROP 都保留。
4. 对证据目录生成 SHA-256 manifest，本地复核列数、JSON 状态、文件哈希和复现命令。
5. 只有全部门禁通过才能将 HC-CV26 设为新父版。

## 8. 预期输出物

| 输出 | 计划相对路径 | 成功条件 |
|---|---|---|
| 预注册协议 | `protocol.json` | 性能测量前生成，含全部门槛 |
| 图审计 | `graph_manifest.json` | 只有 `conv_1→silu_86` 改写 |
| 源码增量 | `HC-CV26-FINAL-SOURCE-R1.patch` | 只含本轮许可改动 |
| 反汇编证据 | `disassembly/` | 可定位 q2 FMLA→SiLU→store，并检查 spill |
| 中间 blob 正确性 | `correctness/blob2_*.sha256` | C0/F1 的 100 输入完全一致 |
| 最终输出正确性 | `correctness/out0_*.sha256` | P/C0/F1 完全一致 |
| fixed-100 原始数据 | `raw/` | P/C0/F1 各 9 进程，全部 JSON 可解析 |
| 配对结果 | `HC-CV26-PAIRED-R1.csv` | 9 轮差值完整 |
| 正式总结 | `HC-CV26-SUMMARY-R1.json` | 含每个门禁 boolean 和唯一决策 |
| 视频结果 | `video/` | 仅 fixed-100 KEEP 时存在 |
| 复现脚本 | `reproduce_hc_cv26.sh` | 从 base+HC24 patch+HC26 patch 可重建 |
| 完整性清单 | `sha256sum.txt` | 本地校验无 mismatch |

## 9. 风险、监测与停止规则

| 风险 | 可观测信号 | 处理 |
|---|---|---|
| q2 累加顺序变化 | `blob 2` 任一 byte 差异 | 立即 `DROP_CORRECTNESS` |
| 新 3×3s2 pack1→8 fused 分支泄漏到其他层 | 该新分支的 hit 层名/形状不是 `conv_1` | 立即终止；既有 B 分支命中不属于泄漏 |
| 寄存器压力或 spill | 反汇编出现热循环频繁栈访问，F1 block 回退 | 不降低正确性标准；未达速度门槛则 DROP |
| SiLU 计算占主导，搬运收益不足 | byte-identical 但节省 `<0.30 ms` | `DROP_BELOW_THRESHOLD`，不与其他改动绑定挑结果 |
| 新代码脚手使 control 变慢 | C0 相对 P 回退 `>0.10 ms` | 修正 control 中性后重新注册 R2，R1 保留 |
| 系统干扰 | governor 改变、CPU0–7 预测 busy `>20%`、温度 `≥75°C` 或块内温差 `>5°C` | 延迟未开始的整个配对块；如数据已开始则标记该整轮无效并补一轮，不只删除单个慢样本；12 次安静检查仍失败则终止 |
| 结果只在 fixed-100 成立 | 完整视频任一场景回退 | `DROP_DEPLOYMENT`，保留 HC-CV24 |
| 实验崩溃/停滞 | 进程退出、无输出、超时 | 保留现场与 exit status，不静默重试 |

只允许以下最终状态：

- `KEEP_FINAL`：正确性、fixed-100、稳定性和完整视频全部通过；
- `DROP_CORRECTNESS`：任一输出不同；
- `DROP_BELOW_THRESHOLD`：正确但收益不足；
- `DROP_PROFILE_REGRESSION`：正确，但诊断 block 回退超过 `0.10 ms`，按预注册提前停止；
- `DROP_STABILITY`：均值改善但胜场/CV/p95 不合格；
- `DROP_DEPLOYMENT`：fixed-100 通过但完整视频不通过；
- `DROP_IMPLEMENTATION`：无法实现精确寄存器尾声。

## 10. 时间表

| 时间窗 | 任务 | 最长预算 |
|---|---|---:|
| T+0:00 | 冻结输入、新源码树、protocol | 0.5 h |
| T+0:30 | 图改写器和 exact-shape runtime 实现 | 2.5 h |
| T+3:00 | build、反汇编、graph/hit audit | 0.75 h |
| T+3:45 | 四重正确性门禁 | 0.75 h |
| T+4:30 | profile 诊断 + fixed-100 三路 9 轮 | 1.0 h |
| T+5:30 | 仅 KEEP 时跑三段完整视频 | 1.5–2.0 h |
| T+7:30 | 汇总、台账、证据同步和哈希复核 | 0.5 h |

计划总时长约 `6–8 小时`。本轮是飞腾 CPU runtime 实验，不使用四卡训练主机，不安排 PPT 或其他材料制作。

## 11. 未通过时的唯一后备路线

源码审计已经确认 `conv_1` 和 `silu_86` 在 8 核上都只有 2 个 channel task。如果 HC-CV26 byte-identical 但净收益低于 `0.30 ms`，下一个新实验才是：

`HC-CV27-SILU86-SPATIAL`：保留未融合图，只把 `silu_86` 的 `320×320×16` 空间域切成至少 8 个静态任务，仍使用完全相同的 FP16 `exp/div`。

该后备路线与 store fusion 的机制不同，必须单独建档、单独对照，不得在 HC-CV26 结果不好时临时加入。

## 12. 本轮成功的定义

HC-CV26 的成功不是“测到一次更快”，而是同时做到：

1. 实现上只修改 `conv_1→silu_86` 边界；
2. 数值上中间 blob 和最终输出全部 byte-identical；
3. 统计上通过预注册的配对、胜场、CV 和 p95 门槛；
4. 部署上三个完整视频场景全部受益；
5. 归因上可以分开报告新代码脚手开销、融合贡献和相对当前终版的真实净贡献；
6. 复现上可从冻结 base + HC-CV24 patch + HC-CV26 patch 重建全部结果。
