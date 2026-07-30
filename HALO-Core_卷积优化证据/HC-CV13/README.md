# HC-CV13：aligned-8 结构化剪枝

## 结论

**DROP_ALL_PRUNING_VARIANTS。** D3000 静态卷积微基准证明 medium 结构有潜在 `0.724428 ms/frame` 收益，但四卡精度恢复后，light、medium、targeted 三个候选均未通过固定 val1000 的双精度门限，因此不进入完整 COCO、模型导出或视频计时。

这条路线严格保留为“硬件静态收益通过、训练精度失败”的负结果，不能计入最终优化贡献。

## 1. 静态硬件触发

只收缩 80×80 局部闭合子图内部通道，外部张量和检测语义维度保持不变，宽度全部按 8 对齐。

| 结构 | 参数下降 | D3000 预测节省 | 静态结论 |
|---|---:|---:|---|
| light | 1.0830% | 0.205096 ms | 未过 0.5 ms 训练触发线 |
| medium | 1.9218% | **0.724428 ms** | **触发训练** |
| targeted | 0.9230% | 0.300332 ms | 未过触发线；作为梯度对照训练 |

medium 受影响卷积合计由 `3.157500` 降至 `2.433072 ms/frame`，`1.297742×`，5/5 独立进程同向获胜。该结果只代表形状级静态上限，不代表可部署模型收益。

## 2. 四卡精度恢复矩阵

固定 HC-MAIN-R3 父权重、COCO train10k/val1k、5 epochs、batch 64/卡、imgsz 640、seed `20260728`；四张卡分别运行 control/light/medium/targeted。按预注册规则选择每个候选 mAP50-95 最高的 epoch。

| 变体 | 最佳 epoch | 参数下降 | mAP50 | mAP50-95 | ΔmAP50 | ΔmAP50-95 | 门禁 |
|---|---:|---:|---:|---:|---:|---:|---|
| control | 4 | 0 | 0.53592 | 0.38817 | 0 | 0 | 参考 |
| light | 5 | 1.0830% | 0.50873 | 0.36658 | −0.02719 | −0.02159 | DROP |
| medium | 5 | 1.9218% | 0.47365 | 0.33502 | −0.06227 | **−0.05315** | DROP |
| targeted | 4 | 0.9230% | 0.51998 | 0.37775 | −0.01594 | −0.01042 | DROP |

门限为 mAP50 下降不超过 `0.005`、mAP50-95 下降不超过 `0.003`。最轻的 targeted 仍分别下降 `0.01594 / 0.01042`，没有任何候选接近部署线。

medium 的 mAP50-95 从 `0.38817` 降至 `0.33502`，绝对下降 `0.05315`，即 **5.315 个百分点**。因此没有必要继续消耗完整 COCO、导出和飞腾整网测速预算。

## 3. 四卡利用记录

正式矩阵共采样 131 次 GPU 监控：

| GPU | 平均利用率 | 峰值显存 |
|---:|---:|---:|
| 0 | 46.23% | 13,834 MiB |
| 1 | 62.69% | 13,384 MiB |
| 2 | 58.98% | 12,944 MiB |
| 3 | 61.74% | 13,380 MiB |

四个候选均有独立权重、结果 CSV、manifest、日志和 GPU 监控；没有以小模型四卡 DDP 的方式浪费通信时间。

## 4. 无效尝试审计

- control/light/medium/targeted R1：Ultralytics 延迟构建模型，脚本在 `get_model()` 前读取 `pruning_records`，训练尚未开始即失败；
- control R2：四进程第一次同时创建 COCO val cache 发生原子重命名竞争；cache 完整后以 R3 重新运行；
- R1/R2 基础设施失败不计入算法三次失败额度，也不进入精度统计。

## 5. R1 文本勘误

[R1 报告](HC-CV13-PRUNE-TRAIN-GATE-R1.json)的结构化指标、阈值和 `DROP_ALL_PRUNING_VARIANTS` 决策全部正确，但末尾英文结论误写为下降 5.286 点，来源是早期 final-epoch 文本常量。

[R2 勘误报告](HC-CV13-PRUNE-TRAIN-GATE-R2.json)保留 R1 SHA256，并按预注册的 best-epoch 比较动态计算为 **5.315 点**。R2 不覆盖 R1，便于审计。

## 6. 关键证据与哈希

- [训练门禁 R1](HC-CV13-PRUNE-TRAIN-GATE-R1.json)：`b7c523f03fa0487f15e378f74b6327299010f1b1e024af0eacbd196d7273527f`；
- [训练门禁 R2 勘误](HC-CV13-PRUNE-TRAIN-GATE-R2.json)：`8f9636eca3881f5f2e2bc2759e5e5c6c87f6e46fcdd3359dd75a834b60447c3f`；
- [R1 汇总程序](HC-CV13-PRUNE-TRAIN-REPORT-R1.py)；
- [R2 动态计算程序](HC-CV13-PRUNE-TRAIN-REPORT-R2.py)：`d5c0b55f…`；
- 原始静态门禁仍保存在本目录既有 `report.json`、`HC-CV13-raw.tar.gz` 和 manifest 中。

GPU 原始训练目录：`/root/autodl-tmp/halo-core/outputs/halo_core/pruning/`。
