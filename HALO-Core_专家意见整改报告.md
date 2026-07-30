# HALO-Core 专家意见整改报告

## 结论先行

本轮已把评审意见转化为可审计的最终作品，而非只修改表述：完成同输入主流框架横评、最终模型检测级相邻 A/B、COCO val5000 默认精度、fixed100 字节一致性、最终模型 `perf stat -r 5`、28 行逐项贡献表、自包含源码/模型/补丁/README/真实样例和 SHA-256 清单。

最终可对外声明：

- 在同一最终模型、同一精确 D4 尾部、同一输出和相同默认精度下，stock NCNN `36.939331 ms`→HALO 最终运行时 `31.699122 ms`，自研运行时净加速 **1.165311×**，耗时降低 **14.186%**。
- 原始 stock NCNN 检测级 `40.479020 ms`→HALO 最终 `31.699122 ms`，最终部署端点加速 **1.276976×**、降低 **21.690%**；该数字明确标为“模型结构/训练/尾部/运行时复合收益”。
- 最终默认精度 COCO mAP50-95=`0.3892509604`，相对同模型 strict FP32 仅 `-0.0003562883`，相对原始 YOLO11n `-0.0010643011`，保留率 `99.7273%`。
- 最终模型四条运行时路线的 fixed100 原始输出流 SHA-256 全部为 `77be09ce…f90f99d`，逐字节一致。
- 飞腾 D3000 上 stock→最终 cycles/input **-8.019%**、IPC **+27.864%**、cache miss rate 相对 **-8.751%**。

## 一、收益边界已拆清

| 类别 | 本作品中的定义 | 可以声明 | 不能声明 |
|---|---|---|---|
| F 框架迁移 | PyTorch/ORT/NCNN 后端整体差异 | 同原始图 strict FP32 的框架差异 | HALO 自研收益 |
| P 参数调优 | packing、线程、精度和 NCNN 公共开关 | 通过数值门禁后的参数敏感性 | 新算法或自研内核 |
| G 图/模型/尾部 | 结构、训练、混合精度、图融合和尾部算法 | 配对准确率后的复合收益 | 纯运行时收益 |
| K 自研运行时 | 飞腾 shape-specific 卷积微核、数据流和融合写回 | 同模型相邻 A/B 的净收益 | NCNN 全部能力 |
| U 上游 | NCNN 已有或回移优化 | 工程基础 | 自有创新 |

本轮实测边界：

- 原始图使用 stock 与 HALO runtime 分别为 `98.152840/98.167440 ms`，没有通用收益；证明最终加速来自目标图/shape 协同，而非把整个 NCNN 的能力包装成自研。
- 最终模型在 stock 上 `36.939331 ms`，累计 runtime flags00 `32.931415 ms`，HC39 `32.528494 ms`，HC44 `31.699122 ms`；只有这些相邻同模型差值进入运行时贡献。
- packing=0→1 虽表面快 24.7%，但数值门禁失败，贡献记 0。

## 二、主流框架横评不再只选弱 baseline

同 original YOLO11n、同 fixed100、strict FP32、CPU0–7、8 线程、仅模型前向、5 次独立进程：

| 路线 | mean (ms) | p50 (ms) | p95 (ms) | CV |
|---|---:|---:|---:|---:|
| PyTorch JIT | 293.812446 | 293.769804 | 303.395386 | 0.355% |
| **ONNX Runtime** | **58.950985** | **58.320648** | **61.645055** | 0.539% |
| stock NCNN | 98.152840 | 97.472100 | 101.347600 | 0.289% |
| HALO runtime + 同原始图 | 98.167440 | 97.659500 | 101.516200 | 0.153% |

ORT 明显快于 stock NCNN，说明横评包含强基线。PyTorch→ORT/NCNN 只解释为框架迁移；最终 HALO 与 ORT 因模型、精度和输出边界不同，不伪装成纯框架 A/B。

## 三、最终检测级主表和逐项贡献

统一条件：100 个冻结 640×640 FP32 预处理张量、默认 NCNN 精度、conf=0.25、IoU=0.7、class-aware NMS、max-keep=300、warmup=5、CPU0–7、8 线程、5 次独立进程。

| 路线 | mean (ms) | CV | 合法归属 |
|---|---:|---:|---|
| original stock NCNN detection | 40.479020 | 0.649% | 原始部署基线 |
| final model + D4 + stock NCNN | 36.939331 | 0.810% | 模型/训练/尾部复合 |
| final + runtime flags00 | 32.931415 | 1.210% | 累计运行时 |
| final + HC39 | 32.528494 | 0.176% | conv7 单项 |
| final + HC39 + HC44 | **31.699122** | **0.290%** | 最终路线 |

| 相邻 A/B | 节省 | 降幅 | 结论 |
|---|---:|---:|---|
| original→final stock | 3.539689 ms | 8.745% | 模型/训练/精确尾部复合 |
| final stock→flags00 | 4.007916 ms | 10.850% | 累计运行时基础 |
| flags00→HC39 | 0.402921 ms | 1.224% | HC39/HC40 conv7 |
| HC39→HC44 | 0.829372 ms | 2.550% | HC44 conv2 |
| final stock→final | **5.240209 ms** | **14.186%** | 自研运行时累计净值 |
| original→final | **8.779898 ms** | **21.690%** | 最终部署复合端点 |

首轮最终矩阵因一次运行中 CPU 利用率从约 362% 降到 299%，flags00 出现 41.832889 ms 异常，整体 CV=10.240% 而判 FAIL。该点未被删除。A7 在确认前规定完整独立重做、不池化、不剔除；确认轮自行通过全部门禁，故作为最终主表，失败轮同时提交。

完整 28 行贡献表另含 D1–D5、RT7、HC-CV17/19/24/32/40/44/52/54/55/56 及 KEEP/DROP/INVALID，二级 checkpoint 统一不计最终模型直接贡献。

## 四、飞腾 CPU 针对性与 PMU 证据

实测平台为 Phytium D3000 EN8-C，8 核 AArch64，ASIMD/NEON、FP16、DOTPROD，L1D/L1I 64 KiB、L2 512 KiB，cache line 64 B，Kylin V10 SP1，kernel 5.4.18-116，GCC 9.3.0。正式运行绑定 CPU0–7、8 线程、performance governor。

针对性实现包括：

- conv1 固定 `640²×3→320²×16` no-pad + Ho16 直接 FP16 kernel；
- conv7 只物化真实会消费的边界 padding，并将热体 outline 为 AArch64 thunk；
- conv2 先完整 shape guard，再进入 outlined H10 热路径；
- pack8 FP16 1×1、精确 SiLU/分段写回和四 anchor NEON DFL；
- 未把 D3000 不支持或未验证的 SVE/I8MM 写入主张。

最终模型 PMU：

| 指标 | stock | final | 变化 |
|---|---:|---:|---:|
| cycles/input | 431,226,157 | 396,646,137 | **-8.019%** |
| instructions/input | 551,251,096 | 648,329,632 | +17.611% |
| IPC | 1.2783 | 1.6345 | **+27.864%** |
| cache miss rate | 3.8007% | 3.4681% | **-0.3326 pp** |

指令增加但周期下降、IPC 大幅提高，支持“数据流与流水线利用率改善”的机制；不虚构“每项都减少指令或 cache miss”。

## 五、准确率和一致性闭环

| 路线 | mAP50-95 | 相对原始 YOLO11n |
|---|---:|---:|
| original YOLO11n PyTorch | 0.3903152615 | 基准 |
| HALO 最终训练终点 PyTorch | 0.3885760473 | -0.0017392142 |
| 最终 NCNN strict FP32 + D4 | 0.3896072487 | -0.0007080128 |
| **最终 NCNN 默认部署 + D4** | **0.3892509604** | **-0.0010643011** |

- 默认部署相对同模型 strict FP32 仅 `-0.0003562883`，通过最大下降 0.003 的门禁。
- stock/flags00/flags10/flags11 的 fixed100 输出流逐字节相同。
- 原始图 PyTorch/ORT/NCNN 余弦相似度均约 `0.9999999999998`，NaN/Inf=0。
- 自研融合哨兵图交给 stock NCNN 的 cosine 仅 `0.290947`，相关速度全部 INVALID；失败证据未删除。

## 六、代码与 README 完整性

`HALO-Core_专家意见整改包/submission/` 已自包含：

- 最终 TorchScript、NCNN param/bin 及哈希；
- 从固定 NCNN commit 应用的唯一累计补丁和 runtime.env；
- 精确 D4 runner、模型转换、COCO 验证源码；
- 完整 NCNN 工具源码，包括 fixed100 输出流、数值导出和检测级 runner；
- 构建、运行、转换、准确率、PMU 命令，预期输出和故障排查；
- 真实 COCO 预测样例、原始预测 gzip、正式结果和 SHA-256；
- 完整训练/历史实验归档 `HC-FINAL-REPRO-R2.tar.gz`，SHA-256=`5c6605ee…f3639b`。

所有 SSH 密码、私钥和机器凭据均未写入提交包。

## 七、论文与专利

现有代码、协议、失败记录、速度/准确率/PMU 表已经具备论文材料基础，并形成稀疏 padding、shape-first outlined 热路径、异构 RegMax 精确尾部等专利候选。当前目录没有投稿回执、录用通知、专利申请号或受理通知书，因此只声明“具备撰写与申请评估条件”，不声明已投稿、已受理、已发表或已授权。

## 八、评审入口

1. `HALO-Core_专家意见整改包/submission/README.md`
2. `HALO-Core_专家意见整改包/docs/05_横向对比与最终统一主表.md`
3. `HALO-Core_专家意见整改包/results/PER_OPTIMIZATION_ATTRIBUTION.csv`
4. `HALO-Core_专家意见整改包/results/formal_final_model_confirm/report.json`
5. `HALO-Core_专家意见整改包/results/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json`
6. `HALO-Core_专家意见整改包/results/platform_final_model/report.json`
7. `HALO-Core_专家意见整改包/submission/MANIFEST.sha256`

