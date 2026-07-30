# HALO-Core 初赛基础强化升级包（R3）

## 1. 本轮强化中心：自研路线

本轮不再把“PyTorch 换成 NCNN”作为创新核心。强化对象严格限定为构建在 stock NCNN 之上的 HALO-Core 自研增量，并拆成三层：

1. **HALO-Head**：面向 P3/P4/P5 的异构 RegMax `12/12/16` 与有界残差定位表达；自研的是容量分配、残差契约和训练/导出协同，不声称发明 DFL。
2. **HALO-Tail**：分类优先筛选、streaming top-k、异构 RegMax 精确解码、残差融合和 AArch64 NEON 四 anchor DFL；自研的是检测语义驱动的数据流和实现，不声称发明 softmax、top-k 或 NEON。
3. **HALO-Kernel**：只在完整 shape guard 命中时启用的 conv1/conv7/conv2 飞腾热路径、稀疏 padding、outlined kernel、精确融合写回与累计数据流；自研的是目标 shape 的算法组织和源码实现，不把 NCNN、OpenMP 或 ARM ISA 本身算作自研。

这三层组成“模型—尾部—卷积运行时协同”的自研路线。最终可量化为两级结果：

- **自研路线复合端点**：original stock NCNN `40.479020 ms` → HALO-Core 最终 `31.699122 ms`，节省 `8.779898 ms`，降低 `21.690%`。其中包含自研模型结构/训练/精确尾部与自研运行时，必须标注为复合结果。
- **纯自研运行时净值**：同一最终模型、同一 D4 尾部和同一输出下，stock NCNN `36.939331 ms` → HALO runtime `31.699122 ms`，节省 `5.240209 ms`，降低 `14.186%`。这是最严格、最适合作为自研性能主张的数字。

按节省的绝对毫秒分解，最终 `8.779898 ms` 中约 `40.32%` 来自模型/训练/精确尾部复合，约 `59.68%` 来自同模型自研运行时。两者共同构成最终路线，但不把框架迁移、公共参数或上游 NCNN 补丁计入自研。

详细定义、机制与证据见 [05_自研路线强化主线.md](05_自研路线强化主线.md) 和 [06_自研路线证据矩阵.csv](06_自研路线证据矩阵.csv)。

## 2. 升级结论

本目录不是另起一套作品，而是在初赛成果上增加一层可审计的强化版本。初赛材料保持原样，继续证明 HALO-Core 已经完成 YOLO11n 在飞腾 CPU 上的部署闭环；总决赛新增证据则负责回答三个初赛阶段没有完全回答的问题：

1. 初赛整体部署数字中，哪些属于框架迁移，哪些能进入 HALO-Core 自研记账；
2. 在 stock NCNN、ONNX Runtime 等强基线下，自研方案是否仍然有效；
3. 每项优化是否同时通过速度、准确率、输出一致性、稳定性和飞腾 PMU 验证。

强化后的最终主结论为：

- 初赛历史部署成果：PyTorch FP32 `203.47 ms` → NCNN 640 `36.9476 ms`，整体部署加速 `5.506988×`，COCO mAP50-95 `0.3917` → `0.390315`。该数字继续保留，但只归类为“框架迁移、工程部署和数据路径的历史复合收益”。
- 强化版同口径端点：original stock NCNN detection `40.479020 ms` → HALO-Core `31.699122 ms`，加速 `1.276976×`，耗时降低 `21.690%`。
- 强化版同模型自研运行时：final model + D4 + stock NCNN `36.939331 ms` → HALO-Core runtime `31.699122 ms`，加速 `1.165311×`，耗时降低 `14.186%`。
- 最终默认精度：COCO val2017 全量 5000 张图 mAP50-95=`0.3892509604`，相对原始 YOLO11n 仅下降 `0.0010643011`，精度保留率 `99.7273%`。
- 四条最终运行时路线的 fixed100 原始输出流 SHA-256 完全相同；最终矩阵 5 次独立重启 CV=`0.290%`。
- 飞腾 D3000 上 stock → final 的 cycles/input 下降 `8.019%`，IPC 提高 `27.864%`，cache miss rate 从 `3.8007%` 降至 `3.4681%`。

## 3. 作品连续演进关系

```mermaid
flowchart LR
    A["初赛起点：YOLO11n PyTorch FP32<br/>203.47 ms / 4.91 FPS"] --> B["初赛部署闭环：NCNN 640<br/>36.9476 ms / 27.07 FPS"]
    B --> C["初赛探索：packing、固定尺寸、Winograd、YUV direct"]
    C --> D["初赛自研原型：Decode-Aware DFL / RegMax / fast tail"]
    D --> E["总决赛模型强化：异构 RegMax 12/12/16 + 精度恢复"]
    E --> F["精确 D4 尾部：NEON DFL + 一致性门禁"]
    F --> G["飞腾运行时强化：累计热路径 + HC39 conv7 + HC44 conv2"]
    G --> H["最终结果：31.699122 ms / 31.55 FPS<br/>mAP50-95 0.389251"]
    I["统一口径：fixed100、CPU0-7、8线程、5次重启"] --> G
    J["强基线：PyTorch JIT / ORT / stock NCNN"] --> G
    K["验证：COCO5000 / byte-exact / perf stat"] --> H
```

初赛最有价值的资产没有被丢弃：YOLO11n 主线、飞腾平台、NCNN 部署、COCO full 精度、检测头压缩思想、原生 C++ 测试工具和正负实验记录都被继承。强化版新增的是严格的贡献边界、最终模型精度闭环、shape-specific 卷积热路径以及可重复的相邻 A/B 证据。

## 4. 初赛主张如何升级

| 初赛表述 | 强化版处理 | 强化后的正式表述 |
|---|---|---|
| PyTorch → NCNN 为 5.51× | 保留为历史部署收益 | 证明工程落地能力，不归入纯自研运行时贡献 |
| packing/layout 为主要创新 | 降级为历史探索 | 新数值门禁未通过的 packing 路线贡献记 0，不进入最终合计 |
| Decode-Aware DFL 是下一代储备 | 升级为最终模型与精确尾部主线 | 结构/训练/尾部复合贡献 `8.745%`，并以 COCO5000 精度闭环 |
| Winograd-N88 证明源码级能力 | 保留为机制探索 | 最终主线改用目标 shape 的累计运行时、HC39 conv7 和 HC44 conv2 相邻 A/B |
| 视频链路 6× 以上 | 保留为演示证据 | 不与 fixed100 检测级主表相加，也不冒充纯模型前向收益 |
| 只与 PyTorch 比较 | 已替换 | 同原始图加入 ORT 和 stock NCNN；ORT `58.951 ms`，强于 stock NCNN `98.153 ms` |

## 5. 最终强化版主链

统一条件：100 个冻结的 640×640 FP32 预处理张量、默认 NCNN 精度、conf=`0.25`、IoU=`0.7`、class-aware NMS、max-keep=`300`、warmup=`5`、CPU0-7、8 线程、5 次独立进程。

| 阶段 | mean (ms) | p50 (ms) | p95 (ms) | CV | 合法归属 |
|---|---:|---:|---:|---:|---|
| original stock NCNN detection | 40.479020 | 40.016860 | 42.909460 | 0.649% | 原始部署基线 |
| final model + D4 + stock NCNN | 36.939331 | 36.542918 | 39.042833 | 0.810% | 模型/训练/精确尾部复合 |
| final + cumulative runtime | 32.931415 | 32.471191 | 35.835474 | 1.210% | 累计自研运行时基础 |
| + HC39 conv7 | 32.528494 | 32.251735 | 34.641123 | 0.176% | conv7 单项 |
| + HC44 conv2 | **31.699122** | **31.380756** | **33.877224** | **0.290%** | 最终路线 |

最终吞吐从 original stock NCNN 的约 `24.70 FPS` 提高到 `31.55 FPS`，吞吐提高约 `27.70%`。

## 6. 证据分级

- `PRIMARY_FINAL`：最终模型、统一检测级边界、5 次独立重启、COCO5000、输出逐字节一致、最终模型 PMU。只有这一层可用于最终定量结论。
- `FRAMEWORK_ONLY`：同原始图 strict FP32 的 PyTorch JIT / ORT / stock NCNN / HALO runtime 横评，只解释框架差异。
- `HISTORICAL_PRELIMINARY`：初赛 203.47 → 36.9476 ms、576 路线和三段公开视频，证明作品演进与工程价值，不进入最终相邻贡献合计。
- `SECONDARY_MECHANISM`：早期 Winograd、Decode-Aware 分支和旧 checkpoint 的机制实验，不替代最终模型主表。
- `DROP/FAIL/INVALID`：数值不一致的 packing、错误 activation sentinel、近似尾部和回归候选，贡献统一记 0，证据保留。

详细的逐阶段数值见 [02_指标演进与贡献归因.csv](02_指标演进与贡献归因.csv)，对外可说与不可说的边界见 [03_对外主张注册表.csv](03_对外主张注册表.csv)，材料更新顺序见 [04_材料强化执行清单.md](04_材料强化执行清单.md)。

## 7. 原始证据入口

初赛证据：

- `../04技术论文/赛题三_技术论文_YOLO11n飞腾CPU高效推理.pdf`
- `../01源代码/源代码材料_YOLO11n飞腾CPU高效推理/05_说明文档和结果证据/results/json/final_route_profiles.json`
- `../01源代码/源代码材料_YOLO11n飞腾CPU高效推理/05_说明文档和结果证据/results/json/open_video_gt6_formal_best3.json`

强化版证据：

- `../HALO-Core_专家意见整改包/results/formal_final_model_confirm/report.json`
- `../HALO-Core_专家意见整改包/results/final_default_accuracy/HC-REVIEW-R1-FINAL-DEFAULT-ACC.json`
- `../HALO-Core_专家意见整改包/results/platform_final_model/report.json`
- `../HALO-Core_专家意见整改包/results/PER_OPTIMIZATION_ATTRIBUTION.csv`
- `../HALO-Core_专家意见整改包/submission/README.md`

## 8. 唯一推荐叙事

> HALO-Core 的自研主体不是 NCNN 框架迁移，而是异构 RegMax 检测头、语义驱动的精确 DFL 尾部和飞腾 shape-specific 卷积运行时的协同设计。统一检测级口径下，自研路线将 original stock NCNN 从 40.479 ms 降至 31.699 ms，复合降低 21.690%；排除模型变化后，同一最终模型上的自研运行时仍净降低 14.186%。最终 COCO mAP50-95 为 0.389251，fixed100 输出逐字节一致，cycles/input 下降 8.019%、IPC 提高 27.864%。初赛 5.51× 仅作为作品工程起点。
