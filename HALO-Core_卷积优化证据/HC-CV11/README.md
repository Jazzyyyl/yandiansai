# HC-CV11：输入预处理—首层卷积边界融合

## Material Passport

- Experiment ID: `HC-CV11`
- Intended parent: 当前 YUV420p/letterbox/normalize + YOLO11n 首层 `3×3s2, 3→16`
- Only change: 把输入颜色转换、缩放/填充、归一化和首层卷积合并为单一边界 kernel
- Platform: 飞腾 D3000，8 线程
- Verification status: `DROP / DUPLICATE_FROZEN`

## 结论

**DROP。** 该路线在同一项目、同一硬件和相同首层形状上已经完成“理论预算 → 独立 kernel → 真实融合到 blob2”的全链路实验；真实融合路径明显回退，因此本轮不以相同变量重复。

理论阶段确实值得尝试：当前预处理加 NCNN 首层约 `0.578846 + 1.021940 = 1.600786 ms`，独立手写首层曾测得 `0.269879 ms`，乐观边界估计为 `0.848725 ms`，理论可节省约 `0.752061 ms`，对应全流程额外 `1.019651×`。但独立 microkernel 的输出与 NCNN 仅 `cosine=0.661638`，不能作为可部署性能。

真实融合到首层输出 `blob2` 后：

- 允许预算：`≤2.909796 ms`（为全流程达到 1.02× 所允许的融合边界上限）；
- 实测 fused YUV→blob2：`7.685110 ms`；
- 相对当前 `1.600786 ms` 边界仅 `0.208297×`，回退约 `6.084324 ms`；
- 相对允许预算超出 `4.775314 ms`；
- 输出 `mean_abs=0.00458233`、`max_abs=0.118599`、`cosine=0.999998`，历史判定为权重/布局语义仍未完全对齐。

仅速度一项已经远低于 HC-CV11 的 `完整预处理+首层 ≥1.10×` 门槛，并且不满足整网正收益。旧 direct-3×3s2 的三个整网拆分候选也分别为 `0.986910×/0.990602×/0.994186×`，全部回退。这满足计划中“旧 direct-3×3s2 退化不能隐藏”和“无新变量不得重复”的停止条件。

## 为什么不重新跑相同实现

1. 首层形状、D3000 ISA、8 线程和 NCNN 数据布局没有改变。
2. 本轮没有提出能消除 `7.685 ms` 中颜色/resize/scatter/权重布局开销的新算法变量。
3. 原样重测只会产生相关噪声，无法构成新的归因实验。
4. 路线作为负结果保留，不计入“纯卷积贡献”，也不进入最终组合。

## 证据

历史原始 JSON 位于 `historical/`：

- `first_layer_fusion_feasibility.json`：理论预算、首层 profile、独立 microkernel 与三个整网拆分门禁；SHA-256 `583bd78d2bce42c9742fb2b13bd723c9776b859fdcce196e89c6e81753bc9968`
- `first_layer_fusion_budget.json`：允许融合边界 `2.909795673 ms`；SHA-256 `7a7c6da3885d2ff1a822b44afb1679ad8c1e88226c731171214ee2cb8f454ecb`
- `first_layer_blob2_fusion_probe.json`：真实 fused YUV→blob2 汇总；SHA-256 `97dad98603891e7557262569024c8ffeffcefb397694b7773b5c24e1f9586176`
- `first_layer_blob2_fusion_probe_raw.json`：逐项原始结果；SHA-256 `d5f5d15a049ff6cd06cf9513df55a421cf28bf45a8959c7256b4e8bfd346b937`

来源远端：`/home/thtf/phytium_vision_turbo/results/json/`。这些历史文件只冻结停止证据，不被重算为本轮速度贡献。
