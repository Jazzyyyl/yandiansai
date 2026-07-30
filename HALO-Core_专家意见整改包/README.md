# HALO-Core 专家意见整改包

本目录用于闭环评审专家提出的六项核心问题：收益归属边界、飞腾平台证据、主流框架横评、逐项贡献、准确率与一致性、完整复现说明。

当前状态：`COMPLETE`。正式结论只引用 `results/` 中通过预注册门禁的结果；失败轮、数值门禁失败和证据更正同样原样保留。

## 目录

- `HALO-Core_专家意见整改报告.md`：评审答复、最终主表、准确率、PMU、代码完整性和论文/专利状态的总入口。
- `docs/01_专家意见整改矩阵.md`：意见—行动—证据—验收状态。
- `docs/02_收益边界与声明规范.md`：NCNN、参数调优、模型/图优化和自研内核的归属边界。
- `protocols/HC-REVIEW-R1-CROSS-FRAMEWORK.json`：跨框架正式实验预注册协议。
- `protocols/HC-REVIEW-R1-AMENDMENT-A1.json`：正式计时前对严格 FP32/packing 实现的具名修正。
- `protocols/HC-REVIEW-R1-AMENDMENT-A2.json`：正式计时前的重启编号与启动哈希审计修正（不改变实验设计）。
- `protocols/HC-REVIEW-R1-AMENDMENT-A3.json`：隔离错误的 512 TorchScript，并从同一 checkpoint 重导出 640 契约模型。
- `protocols/HC-REVIEW-R1-AMENDMENT-A4.json`：在任何 packing 收益前冻结可移植图数值门禁。
- `protocols/HC-REVIEW-R1-AMENDMENT-A5.json`：固定最终模型身份；随后被 A6 的输出边界修正取代。
- `protocols/HC-REVIEW-R1-AMENDMENT-A6.json`：统一原始路线和 HALO 路线为检测级输出边界。
- `protocols/HC-REVIEW-R1-AMENDMENT-A7.json`：首轮稳定性失败后预注册完整独立确认；禁止池化和事后剔除。
- `scripts/benchmark_framework_fixed100.py`：PyTorch JIT/ONNX Runtime 固定 100 张量计时器。
- `scripts/collect_phytium_counters.sh`：`perf stat` 优先、`time -v` 降级的平台计数采集器。
- `results/`：strict 横评、首轮失败、独立确认、COCO 预测、一致性、PMU 原始输出、逐项贡献和真实样例。
- `submission/`：自包含最终模型、累计补丁、尾部/转换/验证/NCNN 工具源码、总 README、文件地图与 SHA-256。
- `MANIFEST.sha256`：整改包内全部可提交文件哈希；`EXTERNAL_ARTIFACTS.sha256`：完整 877 MB 复现归档的外部哈希。

## 最终结论摘要

- strict 原始图：PyTorch JIT `293.812446 ms`，ONNX Runtime `58.950985 ms`，stock NCNN `98.152840 ms`；ORT 是最强通用基线。
- 最终模型检测级：stock NCNN `36.939331 ms`→HALO runtime `31.699122 ms`，自研运行时净降幅 **14.186%**。
- 原始 stock NCNN 检测级 `40.479020 ms`→最终 HALO `31.699122 ms`，复合端点降幅 **21.690%**。
- 默认部署 mAP50-95=`0.3892509604`，相对 strict FP32 同模型仅 `-0.0003562883`；fixed100 四运行时输出流 SHA-256 完全相同。
- 最终模型 PMU：cycles/input **-8.019%**、IPC **+27.864%**、cache miss rate 相对 **-8.751%**。

## 不混算原则

1. PyTorch、ONNX Runtime、NCNN 的比较只回答“框架/后端差异”，使用同一原始 checkpoint 导出的 FP32 模型和同一批输入。
2. NCNN 参数调优只在同一 NCNN 二进制、同一模型内做 A/B。
3. HALO-Core 图/模型收益与运行时内核收益分别对照；不能用 PyTorch→NCNN 的总差值冒充自研贡献。
4. 逐项贡献引用成对消融；交互项存在时不把单项数字直接相加。
5. 不同精度、不同模型、不同计时边界的数字分表展示，禁止直接相减。
