# HALO-Core HC-CV54–57 卷积优化计划完整执行结果

执行时间：2026-07-29 22:55–23:15（Asia/Shanghai）  
执行平台：飞腾主机，CPU 0–7，NCNN commit `56775de50990ab7f16627efdcf5529b49541206f`  
最终部署结论：**保持 HC44，不晋级任何 HC54–HC57 候选。**

## 1. 决策树总表

| 路线 | 实际动作 | 关键结果 | 决策 |
|---|---|---|---|
| HC54 单 OpenMP team | 实现、构建、逐字节正确性、allocation/task trace、局部相位、5块整网 | 整网中位节省 `0.1027 ms`，但截尾仅 `0.0594 ms`、3/5；局部 P95 仅省 `0.0137 ms` | **DROP** |
| HC55A 专用 4/6/8 线程 | 实现、构建、全正确性、三组 mapping trace、局部相位、HC44/C3/8/6/4 五臂×5块 | 6线程相对8线程均值/P95回退 `1.9228/2.8982 ms`；4线程回退 `1.5167/1.7408 ms` | **DROP** |
| HC55B 粒度×线程协同 | 审计启动条件 | HC55A 的 4/6线程均 0/5 优于 HC44，未产生线程数信号 | **NOT_TRIGGERED** |
| HC56 direct packed-B R1 | 补丁后源码审计 | 审计错误假定父源码算术表达式只出现1次；构建和推理均未开始 | **INVALID_NO_RUN** |
| HC56 direct packed-B R2 | 修复审计、构建、逐字节正确性、3对局部相位 | 输入相位3/3变快，但中位仅 `0.01491 ms`，低于 `0.08 ms` | **DROP** |
| HC57 双 L3 簇 | 审计启动条件 | 计划明确要求 HC54/55 先形成稳定候选；该条件未成立 | **NOT_TRIGGERED** |

## 2. HC54：单团队屏障融合

实现只命中 conv4 F(6×6,3×3) 的 `M=8,N=729,K=16`：输入变换/Pack-B 与 GEMM/输出变换共用一个 OpenMP team，中间由 master 按原顺序释放 B scratch、创建 top tile，并以 barrier 隔离。

正确性与结构门全部通过：

- 7组 synthetic fills 和 fixed100 的 `11/12/out0` 全部逐字节一致；
- allocation 事件为 BT `1,507,328 B`、B scratch申请/释放 `1,507,328 B`、top tile `753,664 B`；
- 两段 static loop 的任务线程映射均为 `0,1,2,3,4,5,6,7`；
- 输入/输出同一逻辑迭代由同一线程消费。

性能门：

- 整网均值节省序列：`[-0.0307,-0.1997,0.1588,0.1027,0.1062] ms`；
- 中位 `0.1027 ms`，但20%截尾均值 `0.0594 ms`，仅3/5获胜；
- 整网 P95 中位改善 `0.4756 ms`；
- conv4 局部总阶段中位仅 `0.27666→0.27196 ms`，节省 `0.00470 ms`；局部 P95只节省 `0.01370 ms`。

因此“线程团队重建”并不是足以解释 HC52 视频长尾的主要成本，HC54 按预注册门禁 DROP，未启动 Slovenska600。

## 3. HC55A/HC55B：专用线程数

所有候选保持8个逻辑任务及8线程物理 allocation，只改变 conv4 单团队的实际 worker 数。任务映射、allocation 和输出字节全部正确。

| 路线 | 相对 HC44 均值中位 | 胜场 | 相对 t8 均值中位 | 相对 t8 P95中位 |
|---|---:|---:|---:|---:|
| C3 两团队8线程 | `+0.4457 ms` | 5/5 | — | — |
| 单团队 t8 | `+0.3177 ms` | 5/5 | control | control |
| 单团队 t6 | `-1.5991 ms` | 0/5 | `-1.9228 ms` | `-2.8982 ms` |
| 单团队 t4 | `-1.1990 ms` | 0/5 | `-1.5167 ms` | `-1.7408 ms` |

减少 worker 同时损害均值和尾延迟，说明“短时占满8核干扰编码进程”不是当前可利用方向。HC55A DROP；HC55B 的“HC55A先有信号”前置条件不成立，登记为 NOT_TRIGGERED。

## 4. HC56：transform 直接写 packed-B

R2 intrinsic oracle 保留 full-size B scratch allocation，但不触碰其内容；每个 FP16 Winograd 变换结果以定长 NEON lane-store 写入 BT 最终地址，跳过 B scratch 写入与 transpose-pack 读取。7组填充、fixed100、三个注册输出均与 C3 逐字节一致，dummy allocation 精确为 `1,507,328 B`。

三对输入阶段收益为 `0.01786/0.01268/0.01491 ms`，中位 `0.01491 ms`；局部总阶段中位节省 `0.01226 ms`。方向虽为正，但只达到 `0.08 ms` 晋级线的18.64%，且总阶段 P95 三对仅1对改善，因此按规则 DROP，不进入整网测试。

这说明理论删除的约 `2.85 MiB` scratch 读写不是等价的 DRAM流量；数据大部分停留在私有缓存，同时离散 lane-store 抵消了 transpose 删除收益。若未来重启该方向，必须改成“空间 tile 为 SIMD 轴”的原生向量布局，不能继续堆叠标量散写。

## 5. HC57 启动审计

HC57 计划要求 HC54/55 先形成均值和 P95均稳定的单候选，再讨论两个4核 L3簇的数据所有权。HC54、HC55A均未满足这一条件；此时启动 HC57 会同时混入线程放置、数据分区和缓存所有权，无法保持单变量归因。因此 HC57 合法结论是 `NOT_STARTED_BY_PRECONDITION`，不是“尚未来得及运行”。

## 6. 最终部署与成果口径

- 部署保持 HC44：加权推理 `27.378968→26.673231 ms`，完整链路 `1.014000×`，三场均3/3；
- HC52 固定输入的 `0.4782 ms`、HC54 的 `0.1027 ms`、HC56 的 `0.01491 ms` 都不得累加为部署贡献；
- HC51/52 的 T92 + allocation-preserved micro12 只保留为研究基座；
- 本轮新增可复现实验4个、条件关闭分支2个，没有产生可部署卷积增益。

## 7. 证据

- `HALO-Core_卷积优化证据/HC-CV54-CONV4-SINGLE-OMP-TEAM-BARRIER-ALLOC-PRESERVE-DEV-R1/`
- `HALO-Core_卷积优化证据/HC-CV55A-CONV4-DEDICATED-THREADS-DEV-R1/`
- `HALO-Core_卷积优化证据/HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R1/`
- `HALO-Core_卷积优化证据/HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R2/`
- `HALO-Core_卷积优化证据/HC-CV54-57完成审计.json`
- 同步归档：`tmp/halo_conv_hc54_56_20260729.tar.gz`，SHA-256 `bf7b6ec0e222402b18703e317ac9538ef2a69a3615ebfb9b75cc18c0e9528c4f`。
