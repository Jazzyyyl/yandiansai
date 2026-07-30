# 飞腾平台针对性与 `perf stat` 证据

## 1. 实测平台

| 项目 | 实测值 |
|---|---|
| CPU | Phytium D3000 EN8-C，8 核/8 线程，单路单 NUMA |
| 频率 | 625–2500 MHz；正式实验观察到 `performance` governor |
| ISA | AArch64；ASIMD/NEON、FP16、FP16 FML、DOTPROD、RDM、CRC、AES/SHA 等 |
| 缓存 | 每核 L1D 64 KiB + L1I 64 KiB；L2 512 KiB；系统报告 L3 4 MiB、L4 8 MiB |
| Cache line | 64 B |
| OS/Kernel | Kylin V10 SP1；Linux 5.4.18-116-generic |
| 编译器 | GCC 9.3.0（Kylin），CMake 3.16.3 |
| 绑定 | `taskset -c 0-7`，NCNN 8 线程，`OMP_DYNAMIC=FALSE` |

## 2. HALO-Core 如何针对这台飞腾

- 采用 ARMv8.2 FP16/ASIMD 和 pack8 数据布局，不宣称依赖 x86 AVX 或 GPU。
- conv1 使用固定 `640²×3 → 320²×16` 的 no-pad + Ho16 直接内核，减少首层 padding/中间写回。
- conv7 稀疏 padding 只生成实际会被卷积读取的边界，并把热循环 outline 成 AArch64 thunk，降低热代码体积与分支/取指压力。
- conv2 先判断完整目标 shape，再进入 outlined-H10 热路径，避免在内层循环反复读取 feature flag。
- 精确 SiLU 写回、分段 Concat→INT8 workspace、NEON 四 anchor 尾部都以飞腾支持的 FP16/DOTPROD/ASIMD 为约束；不支持的 I8MM/SVE 路线未写入最终主张。

这些优化并非对任意 YOLO 图都有效：预正式冒烟中，同一 HC44 运行时用于原始 YOLO11n 图时约为 `99.48 ms`，干净 NCNN 为 `99.70 ms`，只有噪声量级差异；在 HALO 部署图上才稳定命中特定 shape。该结果用于证明“图热点+飞腾微架构定向”，而不是泛化宣称“改写了整个 NCNN”。

## 3. `perf stat` 协议

- `perf 5.4.18-110` 从 Kylin 官方包解包到用户目录；内核为 5.4.18-116。
- 普通用户探测因 `perf_event_paranoid=3` 失败，失败 stderr 原样保留。
- 正式硬件计数不修改 sysctl，而是以管理员权限执行 `perf stat -x, -r 5`。
- 每次运行：同一 HALO 图、同一 100 张量、CPU0-7、8 线程、packing=1、warmup=10；计数事件为 cycles、instructions、cache references/misses、context switches、CPU migrations、page faults。
- D3000 PMU 报告 `branches=<not supported>`，故不伪造分支总数，也不计算 branch-miss rate。

## 4. 最终模型主 PMU 表

本表重新绑定最终 param `790333…` / bin `e8357b…`。`perf stat` 包裹整个进程，因此会计入模型加载和 10 次 warmup；它用于解释微架构机制，不替代内部检测级计时主表。

| 指标（`perf stat -r 5`） | stock NCNN | 最终 flags11 | 变化 |
|---|---:|---:|---:|
| cycles/input | 431,226,157 | 396,646,137 | **-8.019%** |
| instructions/input | 551,251,096 | 648,329,632 | +17.611% |
| IPC | 1.2783 | 1.6345 | **+27.864%** |
| cache references | 14,700,967,767 | 17,539,555,899 | +19.309% |
| cache misses | 558,744,666 | 608,293,915 | +8.868% |
| cache miss rate | 3.8007% | 3.4681% | **-0.3326 pp；相对 -8.751%** |
| context switches | 544,192 | 527,119 | -3.137% |
| CPU migrations | 5,598 | 5,128 | -8.396% |
| page faults | 61,777 | 61,930 | +0.248% |

动态指令数增加而 cycles 下降，IPC 提升 27.864%，说明主要收益来自把计算和数据移动重排为更适合 D3000 ASIMD/FP16 流水与缓存的数据流，而非简单删指令。绝对 cache references/misses 均增加，不能包装成“缓存访问减少”；准确表述是 miss rate 下降且流水线利用率显著提高。

## 5. 相邻开关的最终模型周期证据

| A/B | cycles | instructions | IPC | cache miss rate（相对） |
|---|---:|---:|---:|---:|
| stock→累计 flags00 | **-6.377%** | +17.405% | **+25.403%** | -9.532% |
| flags00→HC39 conv7 | **-0.825%** | +0.088% | **+0.922%** | +0.625% |
| HC39→HC39+HC44 conv2 | **-0.936%** | +0.086% | **+1.032%** | +0.236% |
| stock→最终 flags11 | **-8.019%** | +17.611% | **+27.864%** | -8.751% |

HC39、HC44 都以几乎不增加动态指令的代价降低 cycles 并提高 IPC，与检测级相邻 A/B 的正收益方向一致。单项 cache miss rate 略升，所以机制结论限定为热路径/流水线效率改善，不声称每项都降低缓存 miss。

## 6. 旧分支 PMU 的处理

早期 39.59B→36.66B cycles、IPC 1.263→1.590 的表使用 bin `256b1502…`，并非最终准确率权重。它已降级为 `SECONDARY_BRANCH`，原始 CSV 保存在 `results/platform_secondary_branch/`；最终报告只采用本文件第 4–5 节的 `e8357b…` 结果。

最终原始 CSV、stdout、stderr、SHA-256 和汇总报告位于 `results/platform_final_model/`。
