# HC-CV12：三层 mixed-QAT + NCNN INT8 DOTPROD

## 结论

**KEEP。** 三个经 D3000 转换全包微基准筛选的热点卷积，已经完成“四卡训练 → 完整 COCO → 权重固化 → CPU 导出 → NCNN 精确映射 → 500 图 KL 校准 → 飞腾配对测速 → 5000 图精度门禁”的完整闭环。

最终只量化以下三层，其余网络节点和 HALO-D4 后处理不变：

| PyTorch 层 | PNNX 节点 | NCNN 层 | 形状 |
|---|---|---|---|
| `model.4.cv2.conv` | `convbn2d_10` | `conv_11` | 1×1，80²，96→128 |
| `model.5.conv` | `convbn2d_11` | `conv_12` | 3×3s2，80²，128→128 |
| `model.16.cv1.conv` | `convbn2d_44` | `conv_44` | 1×1，80²，256→64 |

量化脚本审计到的 INT8 卷积集合严格等于 `{conv_11, conv_12, conv_44}`，没有误量化其他层。

## 1. 训练与精度选择

四张 RTX 4080 SUPER 分别运行 control、full-QAT、mixed-QAT、weight-QAT；固定 COCO train10k/val1k、5 epochs、batch 64、seed `20260728`。小模型采用“一卡一候选”并行，避免四卡 DDP 通信开销。

正式完整 COCO val2017 结果：

| 变体 | mAP50 | mAP50-95 | 判定 |
|---|---:|---:|---|
| control | 0.533150 | 0.378282 | 参考 |
| 三层 mixed fake-quant | 0.533498 | 0.378183 | PASS |
| 三层 weight-only | 0.533923 | 0.379135 | 精度诊断；激活仍为浮点 |
| materialized mixed-QAT | 0.533482 | 0.378604 | **部署父权重** |

full-QAT 没有被提升为部署候选；最终使用 mixed-QAT。materialized R2 保存为 FP32，重新加载逐元素检查通过，checkpoint SHA256 为 `3976ee3e…f4f53`。

## 2. NCNN 转换与数值门禁

CPU PNNX/NCNN 转换输出元素数为 `1,113,600`，相对 PyTorch 常量输入参考：

- 最大绝对误差：`0.000602722 < 0.001`；
- 平均绝对误差：`0.000012556`；
- 余弦相似度：`0.9999999999991082`；
- 判定：PASS。

随后使用固定 COCO val2017 500 图、RGB、640×640、KL、8 线程生成全网校准表，只抽取三层对应的 6 行 activation/weight scale 交给 `ncnn2int8`。

## 3. 统一口径速度门禁

口径与先前正式基线一致：100 个固定真实输入张量、warmup 10、8 线程、绑核 0–7、packing 开启、独立进程 3 次、顺序 AB/BA/AB、相同 HC-CV06 runner 和 HALO-D4 尾部。

| 精度通道 | FP32 图模型尾 | 三层 INT8 模型尾 | 净节省 | 配对中位倍速 | 获胜 | 候选 CV | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| production default | 30.948840 ms | 29.950484 ms | **0.998356 ms** | **1.032207×** | 3/3 | 0.3494% | KEEP |
| strict FP32 flags | 82.834782 ms | 77.628030 ms | **5.206752 ms** | **1.066897×** | 3/3 | 0.6431% | KEEP |

这里的 strict-FP32 仍会执行模型文件中显式的 INT8 卷积，但关闭其余 NCNN FP16 storage/arithmetic；它用于确认两条精度通道方向一致。

## 4. 飞腾完整 COCO 门禁

| 后端/图 | mAP50-95 | mAP50 | 推理模式 | 判定 |
|---|---:|---:|---|---|
| GPU materialized 参考 | 0.378604 | 0.533482 | PyTorch FP32 | 参考 |
| 飞腾 FP32 NCNN | 0.379839 | 0.538940 | strict FP32 | PASS |
| 飞腾三层 INT8 NCNN | 0.377211 | 0.535468 | production default | **PASS** |

三层 INT8 相对同机 FP32 的差值为：

- mAP50-95：`−0.00262754`，门限 `−0.003`；
- mAP50：`−0.00347214`，门限 `−0.005`。

相对 GPU materialized 参考，INT8 的 mAP50-95 差值为 `−0.00139329`，mAP50 反而为 `+0.00198657`。

### 计时使用限制

完整 COCO 报告中的 FP32 `85.740 ms` 与 INT8 `31.043 ms` **不可用于三层 INT8 速度归因**，因为两次精度验证分别使用 strict-FP32 和 production-default。速度贡献只引用上面的同精度配对 100 张量门禁。综合 R2 报告已显式固化这一限制；R1 的结构化指标和 KEEP 决策没有变化。

## 5. 无效尝试审计

- QAT R1：COCO cache 并发创建竞争；
- QAT R2：外层可见卡与 Ultralytics `--device 0` 冲突；
- QAT R3/R4：Torch 2.0 fake-quant inference buffer 与 EMA 更新冲突；
- full-QAT R5：全部产物和 PASS manifest 已写完，Python 退出阶段发生 PyTorch teardown `exit 134`，按预注册规则不提升；
- materialize R1：误保存 FP16，重新加载最大 logit 误差过大；保留失败记录，R2 改为 FP32 后通过；
- export R1：CUDA eager/trace 非确定性数值门禁失败；R2 改为 CPU export 后通过。

这些项目均不计入算法收益。

## 6. 关键证据与哈希

- [GPU 子集 QAT 门禁](HC-CV12-QAT-GATE-R1.json)：`0be20cf7…`；
- [GPU 完整 COCO QAT 门禁](HC-CV12-QAT-FULLVAL-GATE-R1.json)：`830060a2…`；
- [materialized 完整 COCO](HC-CV12-QAT-PLAIN-FULLVAL-R1.json)：`355e40e8…`；
- [FP32 NCNN 转换](HC-CV12-QAT-NCNN-FP32-R1.json)：`c5f821ad…`；
- [三层 INT8 映射](HC-CV12-QAT-NCNN-INT8-R1.json)：`f3d0d778…`；
- [配对网络速度门禁](HC-CV12-QAT-NETWORK-GATE-R1.json)：`593038f9…`；
- [飞腾 FP32 完整 COCO](HC-CV12-QAT-CPU-FP32-FULLVAL-R1.json)：`4a0ad243…`；
- [飞腾 INT8 完整 COCO](HC-CV12-QAT-CPU-INT8-FULLVAL-R1.json)：`9d91c028…`；
- [综合 R2 门禁](HC-CV12-QAT-CPU-COMPOSITE-GATE-R2.json)：`82f7f2c7…`；
- [最终完整证据包](HC-CV12-QAT-FINAL-EVIDENCE-R1.tar.gz)：`dc8f020debb5b8f7218a9753b67384d2c72a9fd9f21997061c7e833db780dbd5`。

原始训练资产位于 GPU 主机 `/root/autodl-tmp/halo-core/outputs/halo_core/`；部署和测速资产位于飞腾主机 `/home/thtf/phytium_vision_turbo/results/halo_conv/HC-CV12-QAT/`。
