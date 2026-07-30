# HALO-Core：HC-CV52/53 后卷积深度调研与下一轮执行计划

更新时间：2026-07-29  
目标平台：飞腾 D3000，CPU0-7，NCNN 冻结提交 `56775de50990ab7f16627efdcf5529b49541206f`  
当前可部署版本：`HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3`

## 0. 结论先行

1. **HC52 不是失败路线，而是“固定推理通过、真实视频长尾未通过”的高价值候选。**固定100帧 9 次重启中，相对 HC44 父版本中位节省 `0.478200 ms`、9/9 获胜、P95 中位改善 `0.518800 ms`；但完整视频中 `slovenska_street` 只有 2/3 获胜，推理 P95 回退 `2.103%`，因此必须 DROP，当前部署仍为 HC44。
2. **下一轮不应继续换 F43/SGEMM，也不应继续缩小工作区。**真实 conv4 已确认走 Winograd F(6×6,3×3)；历史精确形状中 F63 明显优于 F43/SGEMM；HC50 又证明“局部更快但改变 allocation”会使整网回退。
3. **最高优先级是 HC54：单 OpenMP 团队、两阶段屏障、保持 allocation 顺序。**它保留 HC51 的 T92+micro12 缓存收益，同时把输入变换/打包与 GEMM/输出变换放进同一个线程团队；两段 `schedule(static)` 在同一并行区中对相同 8 个 N 任务保持一致映射，让写入 BT 的线程继续消费相同 BT 分片，并减少一次团队退出/进入。
4. **PASSIVE 等待策略已经排除。**HC53 同二进制四因子诊断显示，PASSIVE 使绝对推理增加约 `3.53–3.84 ms`，时间片数量约放大 `19.64×`，且没有改善候选相对 C0 的 P95；不能把环境变量调参伪装成卷积优化。
5. **若 HC54 不能同时改善均值和长尾，再做专用线程数与任务粒度协同；最后才做直接 packed-B。**绑核、无分配保护的微块、同步流水、direct row path 已有明确负证据，不重复投入。

## 1. 当前热点与理论上限

HC44 部署后画像：release 均值 `29.075567 ms`；诊断网络 `30.668100 ms`，其中卷积合计 `20.111770 ms`，占 `65.5788%`。卷积前三名如下：

| 层 | 诊断均值 | 占诊断网络 | 当前状态 |
|---|---:|---:|---|
| conv1 | 1.229233 ms | 4.01% | 已有 HC32 自研路径，不在本轮重复 |
| conv7 | 1.227900 ms | 4.00% | HC40 已正式视频 KEEP |
| conv4 | 1.002067 ms | 3.2675% | 本轮目标 |

因此，单独把 conv4 完全消除的不可实现上限也只有约 `1.002 ms`；任何声称数毫秒收益的 conv4 单点结果，都必须优先怀疑二进制漂移、工作区布局或测量污染。

## 2. conv4 的真实计算路径

精确形状：输出 `160×160`，输入通道 `16`，输出通道 `8`，`3×3 s1`。NCNN 实际选择 Winograd F63：

- `M=8`：输出通道/pack；
- `N=729`：`ceil(160/6)²=27²` 个 Winograd tile；
- `K=16`：输入通道；
- `B=64`：F63 变换域元素数。

原启发式得到 `TILE_M=8, TILE_N=732, TILE_K=16`，所以 `nn_M=nn_N=nn_K=1`。输入阶段虽然内部可用多线程，但 GEMM+输出阶段只有一个外层任务，8 核利用不足。HC46 将 `TILE_N` 改为 `92`，生成 8 个 N 任务，正好覆盖 8 核。

## 3. 缓存工作集为什么决定成败

D3000 已实机确认：每核 L1d/L1i 64 KiB、私有 L2 512 KiB；CPU0-3 与 CPU4-7 各共享 4 MiB L3；CPU0-7 共享 8 MiB L4。

T92 时每个 worker：

| 对象 | 计算 | 大小 |
|---|---:|---:|
| BT 分片 | `92×64×16×2` | 188,416 B（184 KiB） |
| 原完整 B scratch | `92×64×16×2` | 188,416 B（184 KiB） |
| micro12 活跃 scratch | `12×64×16×2` | 24,576 B（24 KiB） |
| top scratch | `92×64×8×2` | 94,208 B（92 KiB） |

由此得到：

- 完整输入工作集：`BT + B scratch = 376,832 B`，占私有 L2 `71.875%`；
- micro12 输入活跃工作集：`BT + 24 KiB = 212,992 B`，占 L2 `40.625%`；
- GEMM+输出活跃工作集：`BT + top = 282,624 B`，占 L2 `53.906%`；
- HC48 同时保留三块 scratch：`471,040 B`，占 L2 `89.844%`，与其 P95 失败一致。

HC51 局部相位进一步验证缓存假设：

| 相位 | T92 控制 C1 | 保留分配 micro12 C3 | 改善 |
|---|---:|---:|---:|
| 输入变换+pack | 0.322610 ms | 0.206030 ms | 36.14% |
| GEMM+输出变换 | 0.114830 ms | 0.089660 ms | 21.92% |
| conv4 相位总计 | 0.435090 ms | 0.295540 ms | 32.07% |

关键不是只缩小 scratch，而是**保持原分配大小与生命周期、只缩小活跃触碰区**。HC50 缩小实际 allocation 后，局部快 `0.15014 ms`，整网却回退 `1.2575 ms`；HC51 恢复原 allocation 后，T92→micro12 的整网中位收益恢复为 `0.3248 ms`。

## 4. 已完成实验与可用结论

| 实验 | 结论 | 关键证据 | 是否计部署贡献 |
|---|---|---|:---:|
| HC45 direct row tile | INVALID | trace=0，真实路径不是 direct pack8 | 否 |
| HC46 T_N sweep | 选择 T92 | C0→T92 `0.2346 ms`、5/5、P95正向 | 否，开发筛选 |
| HC47 T92 formal | DROP | 父版 P95 中位回退 `0.2720 ms` | 否 |
| HC48 同任务流水 | DROP | 4/5，P95 中位回退 `0.4014 ms` | 否 |
| HC49 绑核因子 | DROP | 绑核本身 4/5，P95 回退 `0.2981 ms` | 否 |
| HC50 micro12 缩 allocation | DROP | 局部快、整网回退 `1.2575 ms` | 否 |
| HC51 micro12 保留 allocation | SELECT | T92→C3 `0.3248 ms`，父版→C3 `0.5303 ms` | 否，开发筛选 |
| HC52 fixed100 formal | 条件 KEEP | 父版→候选 `0.4782 ms`、9/9、P95 `+0.5188 ms` | 否，尚缺视频 |
| HC52 25,794帧视频 | DROP | 加权仍快 `0.267743 ms`，但 Slovenska 长尾门失败 | 否 |
| HC53 OMP 因子诊断 | 排除 PASSIVE | PASSIVE 绝对延迟显著恶化，未修复相对 P95 | 否 |

当前唯一部署基线仍是 HC44：加权推理 `27.378968→26.673231 ms`、完整链路 `1.014000×`，三场均 3/3。

## 5. HC52 视频失败的精确解释

### 5.1 总体不是负优化

完整视频 25,794 帧中：

- 加权推理：`26.284196→26.016453 ms`，节省 `0.267743 ms`，加速 `1.010291×`；
- 加权完整链路：`48.320703→48.085708 ms`，节省 `0.234995 ms`，加速 `1.004887×`；
- 所有源帧/输出帧完整，代表输出逐帧一致。

### 5.2 失败集中在 Slovenska 长尾

| 指标 | HC44 父版 | HC52 候选 | 变化 |
|---|---:|---:|---:|
| 推理均值 | 26.261133 | 26.162833 | 节省 0.098300 ms |
| 推理 P50 | 25.373600 | 25.043500 | 节省 0.330100 ms |
| 推理 P95 | 31.403733 | 32.064000 | 回退 0.660267 ms / 2.103% |
| 推理重启 CV | 0.343% | 1.474% | 候选波动增大 |
| 完整均值 | 60.537133 | 60.603000 | 回退 0.109% |
| 完整 P95 | 81.340767 | 81.670967 | 回退 0.406% |

候选的 P50 明显更快，而均值/P95 被少数慢帧拖累。第一对候选均值回退 `0.4068 ms`，其 mean/P50 比仍只有 `1.0631`，在预注册有效范围内，不能以“污染”为由删除。

### 5.3 HC53 表明长尾不在 conv4 局部主体

同一 HC51 视频二进制、Slovenska 前600帧、4臂×3块诊断中，默认等待策略下：

- 候选相对 C0 的整网均值/P50/P95中位收益：`0.8039/0.6117/1.1089 ms`；
- 候选局部 conv4 均值/P95中位收益：`0.663174/0.801778 ms`；
- 局部 conv4 P95 三块都明显优于 C0，但整网 P95 只 2/3。

这说明 HC52 的局部路径在长尾上也更快；失败来自阶段边界、线程团队、同机编码负载与网络其他并行区的交互，而不是 micro12 算术本身。

PASSIVE 诊断同时给出反证：

- C0 绝对推理中位约 `27.1259→30.6512 ms`，增加 `3.5253 ms`；
- 候选约 `26.2867→30.1245 ms`，增加 `3.8378 ms`；
- 进程时间片中位约 `150,996→2,965,245`，约 `19.64×`。

因此停止 PASSIVE/GOMP_SPINCOUNT 调参路线。

## 6. 文献方法与本项目的映射

1. Lavin 与 Gray 的经典工作说明 Winograd 用较少乘法换取变换与额外存储；但我们的 F63 已是该形状最快算法，算法切换空间已关闭。[Fast Algorithms for Convolutional Neural Networks](https://openaccess.thecvf.com/content_cvpr_2016/html/Lavin_Fast_Algorithms_for_CVPR_2016_paper.html)
2. 面向移动 ARM 的 region-wise multi-channel 实现强调分区、通道复用、NEON 与有限缓存协同；HC50/51 的 micro12 正是这一方向在 NCNN F63 上的形状特化。[Efficient Winograd or Cook-Toom Convolution Kernel Implementation on Widely Used Mobile CPUs](https://arxiv.org/abs/1903.01521)
3. L3 Fusion 指出低通道变换卷积尤其适合利用共享 L3，而不是只按私有 L2 独立设计。D3000 的两个 4 MiB L3 簇使“两级分区”具备硬件基础，但应排在单团队方案之后。[L3 Fusion: Fast Transformed Convolutions on CPUs](https://arxiv.org/abs/1912.02165)
4. 2024 ARMv8 融合 Winograd 工作提出融合阶段、z-shaped 数据布局、ping-pong GEMM 和多维并行，并在 Phytium 2000+ 上报告显著提升；其绝对数字不能直接迁移到 D3000/YOLO11n，但方法顺序与我们的实测完全一致：先解决布局与并行阶段，再做汇编微核。[Optimizing Winograd Convolution on ARMv8 processors](https://arxiv.org/abs/2411.16152)
5. OpenMP 规范保证：在**同一 parallel region**中，两个迭代数相同且同为 static schedule 的 worksharing loop 可保持一致的逻辑迭代→线程分配。这为 HC54 的“同线程写 BT、同线程读 BT”提供了规范依据；两个独立 parallel region 没有该保证。[OpenMP worksharing-loop](https://www.openmp.org/spec-html/5.0/openmpsu41.html)
6. GNU libgomp 文档说明 PASSIVE 会让等待线程不主动消耗 CPU，而 `GOMP_SPINCOUNT` 控制自旋后休眠；对本模型大量短并行区而言，频繁休眠/唤醒的实测代价远大于理论节能收益。[OMP wait/spin documentation](https://gcc.gnu.org/onlinedocs/gcc-15.1.0/libgomp/GOMP_005fSPINCOUNT.html)
7. 当前冻结 NCNN F63 实现仍采用变换→pack→GEMM→输出的分阶段结构，下一轮应在该精确代码上做最小改动，而不是整库替换。[Pinned NCNN Winograd source](https://github.com/Tencent/ncnn/blob/56775de50990ab7f16627efdcf5529b49541206f/src/layer/arm/convolution_3x3_winograd_fp16s.h)

## 7. 下一轮实验顺序

### HC54：单团队、屏障分阶段、保持 allocator（最高优先级）

目标：保留 HC51 的局部均值收益，同时减少并行区边界和跨阶段任务漂移。

实现约束：

1. 只命中 `M=8,N=729,K=16,B=64,out=160×160`；其他形状逐指令走旧路径。
2. `TILE_N=92`、micro12、BT 结构、GEMM 微核、输出变换和累加顺序不变。
3. 保留当前 allocation 调用顺序与大小：先 full-size `B_microX`，输入阶段后由 `omp master` 释放；再由同一 master 创建原尺寸 `top_tileX`，随后显式 barrier。
4. 使用一个 `#pragma omp parallel num_threads(nT)`：
   - 第一个 `omp for schedule(static)` 完成 8 个输入变换/pack 任务；
   - 隐式 barrier 保证 BT 完整；
   - master 完成 release/create，显式 barrier；
   - 第二个 `omp for schedule(static)` 完成相同 8 个 GEMM/输出任务。
5. 不做 input/GEMM 重叠，不同时持有三块活跃 scratch，避免重复 HC48。

开发门槛：

- 7 synthetic fills + fixed100 的 11/12/out0 全部逐字节一致；
- allocation 事件序列、大小和生命周期与 HC51 候选一致；
- 两段循环均为 8 tasks，静态映射一致，CPU0-7 覆盖；
- 对 HC51 候选做 5 个成对块：整网均值中位与20%截尾均至少节省 `0.08 ms`，至少 4/5，P95 中位不回退；
- 局部 conv4 P95 至少改善 `0.05 ms`；
- 随后立即做 Slovenska 前600帧三对对抗门：推理均值 3/3、P95 至少 2/3、完整均值不回退。

停止规则：任一正确性、allocation 或任务映射门失败立即停止；若局部改善但整网回退，先审计 allocator，不允许重复同配置碰运气。

### HC55A：专用线程数隔离（HC54 长尾门失败时启动）

保持 T92、8 个逻辑任务和所有 allocation 不变，只让两个 conv4 worksharing loop 使用专用团队 `{4,6,8}`；4/6线程通过 static schedule 顺序消费 8 个任务。目的不是绑核，而是降低短时占满8核对编码进程的干扰。

门槛：固定100帧均值至少保留相对 HC44 `0.30 ms` 的收益；Slovenska 600帧 P95 3对中至少 2对改善；若 4/6线程均显著损失均值且不改善 P95，则关闭线程数路线。

### HC55B：任务数与线程数协同（仅 HC55A 有信号时）

候选矩阵：`8线程/T92/8任务`、`7线程/T108/7任务`、`6线程/T124/6任务`。每个候选必须重新计算 BT/top 工作集，并使用“逻辑 tile 与物理 allocation extent 分离”避免把分配器变化混入并行度贡献。`4线程/T184` 的 GEMM 活跃工作集约超过私有 L2，应只作一次淘汰探针。

### HC56：transform 直接写 packed-B（第二主路线）

当前 micro12 每次 conv4 仍把 `N×K×B=746,496` 个 FP16 元素先写 B scratch、再读出并写 BT；仅 scratch 写+读约 `2,985,984 B = 2.847656 MiB`。HC56 将变换结果按 packed-B 行步长直接写入 BT，目标是删除这段 L1/L2 搬运。

约束：

- 第一版仍保留 full-size dummy allocation，先隔离数据流收益；
- 累加顺序和 GEMM 输入字节必须与 HC51 完全一致；
- 先做 exact-shape 单层相位，输入阶段至少节省 `0.08 ms` 才进整网；
- 若直接写布局需要大规模新汇编，先做 C++/intrinsic oracle，不直接投入最终微核。

### HC57：双 L3 簇两级融合（后备高风险路线）

只在 HC54/55 已稳定后尝试：将 N tiles 分成两个簇级分区，每个 4核组在各自 4 MiB L3 内消费 BT/输出；不使用 HC49 已失败的全局强绑核，而是把“簇级数据所有权”和“线程放置”拆成两个独立因子。若无法在相同视频口径下稳定改善 P95，停止，不做复杂 nested OpenMP。

## 8. 正式晋级流程

任何新候选必须依次通过：

1. **开发正确性**：7 fills + fixed100 三输出逐字节一致；源码、补丁、二进制、反汇编、task trace 冻结。
2. **5块开发筛选**：父版本 P、同二进制 C0、候选 C1；中位、20%截尾、胜场、P95、CV 同时判断。
3. **9重启 fixed100 正式门**：继续使用 HC52 门槛，不能因结果接近而放宽。
4. **Slovenska 600帧对抗门**：只用于提前淘汰长尾，不申报贡献。
5. **25,794帧完整视频门**：三场各3对，推理和完整链路分别判定，逐帧一致；只有全部通过才升级部署。
6. **升级后重新画像**：重新计算卷积占比，再选择下一层；禁止把旧 profile 时间直接相加为新版本耗时。

## 9. 时间预算（从下一轮启动算起）

| 时间 | 工作 | 退出条件 |
|---|---|---|
| 0–3 h | HC54 源码、allocation trace、单元构建 | allocation/字节正确性任一失败即修复，不计时 |
| 3–6 h | HC54 局部相位+5块整网 | 未达 0.08 ms 或 P95 回退则 DROP |
| 6–8 h | Slovenska 600帧三对 | 长尾门失败则转 HC55A |
| 8–12 h | HC54 9重启正式，或 HC55A 线程数筛选 | 只保留一个候选 |
| 12–18 h | 条件触发完整视频门 | 任一正式 gate 失败保持 HC44 |
| 18–24 h | 若前线失败，启动 HC56 packed-B oracle | 输入阶段未达 0.08 ms 即停止 |

本轮全部是 CPU 内核实验，不启动四卡训练；训练主机继续留给后续模型路线，避免把 GPU 预算与飞腾推理调优混在同一归因链中。

## 10. 明确关闭的路线

- direct pack8 row tile：HC45 未命中真实路径；
- F43/SGEMM 重选：HC09 精确形状已显著更慢；
- 同时持有多 scratch 的单任务流水：HC48 P95 失败；
- 只缩实际 micro scratch allocation：HC50 整网灾难性回退；
- 全局线程绑核：HC49 未恢复 P95；
- `OMP_WAIT_POLICY=PASSIVE/GOMP_SPINCOUNT=0`：HC53 绝对延迟显著恶化；
- 未通过视频门就累计 `0.4782 ms` 为部署贡献：禁止。

## 11. 证据位置

- 固定100帧正式结果：`HALO-Core_卷积优化证据/HC-CV52-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-FORMAL-R1/`
- 25,794帧视频结果：`HALO-Core_卷积优化证据/HC-CV52-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-FORMAL-VIDEO-R1/`
- OMP 尾延迟诊断：`HALO-Core_卷积优化证据/HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1/`
- 全部实验登记：`HALO-Core_卷积优化证据/registry.csv`
- 时间顺序日志：`HALO-Core_卷积优化证据/执行日志.md`

最终决策：**保留 HC51/52 的 T92+allocation-preserved micro12 作为研究基座，但不部署；下一实验唯一主线为 HC54 单团队屏障融合。**

## 12. 计划执行结果（2026-07-29）

本计划已按条件决策树执行完毕：HC54、HC55A、HC56 R2 均因预注册性能门失败而 DROP；HC55B 与 HC57 分别因上游信号和稳定候选前置条件不成立而 NOT_TRIGGERED。没有候选进入正式视频门，部署保持 HC44。完整结果见 [HC-CV54–57 完整执行结果](HALO-Core_HC-CV54-57完整执行结果.md)。
