# HC-CV14：最终组合归因与 K2 leave-one-out

## 结论

- **最终运行时：KEEP `HC-CV01 + HC-CV03 + HC-CV04`。**
- **最终模型：KEEP `HC-CV12` 三个 mixed-QAT INT8 卷积岛。**
- **HC-CV05 K2：`DROP_IN_FINAL_COMBINATION`。** 它在早期独立链路中曾有微小正收益，但在最终组合上下文中不再成立，因此没有被包装进最终路线。

## R1：七变体完整归因

固定 100 个真实输入 tensor、warmup 10、8 线程、CPU 0–7、packing 开启；七个变体、default/FP32 两种精度、三个独立进程重启，共 42 份原始 runner 报告。主要指标为固定 HC-D4 尾部下的 `model_tail mean`。

默认精度的归因结果：

| 项目 | 节省 / 交互 |
|---|---:|
| HC-CV01 FP16 exp 单项 | +0.991948 ms |
| HC-CV03 op2 前向增量 | +1.213175 ms |
| HC-CV04 N6 条件增量 | +0.412109 ms |
| HC-CV05 K2 条件增量 | **−0.339232 ms** |
| HC-CV01 + HC-CV03/04/05 运行时组合 | +2.513236 ms |
| 运行时交互项 | +0.235237 ms |
| HC-CV12 mixed INT8 leave-one-out | +0.648965 ms |
| R1 完整候选 | 32.456802 → 29.294600 ms，+3.162201 ms，1.107945× |

R1 的 final 在 default 与 FP32 两条门禁均为 KEEP，但 R1 同时证明 K2 的最终条件贡献为负，因此继续触发 R2，而不是直接冻结带 K2 的候选。

## R2：K2 精确 leave-one-out 与最终选路

R2 从同一干净 NCNN commit 重建不含 K2 的组合，只改变 `K_UNROLL=2 → 1`；覆盖 FP32 图和 mixed-INT8 图、default/FP32 两种运行精度、三个独立重启，共 30 份原始报告。

| 口径 | K2 候选 | 无 K2 候选 | 无 K2 节省 | 方向 |
|---|---:|---:|---:|---:|
| default，FP32 图 | 30.294627 ms | 30.113031 ms | +0.181596 ms | 3/3 |
| default，mixed-INT8 图 | 29.492781 ms | 29.348830 ms | +0.143952 ms | 3/3 |
| FP32 护栏，FP32 图 | 82.843501 ms | 82.484379 ms | +0.359122 ms | 2/3，护栏通过 |
| FP32 护栏，mixed-INT8 图 | 76.896983 ms | 76.713129 ms | +0.183855 ms | 2/3，护栏通过 |

最终无 K2 候选相对干净基线：

| 口径 | 基线 | final | 节省 | paired median | 获胜 | final CV |
|---|---:|---:|---:|---:|---:|---:|
| default | 32.356471 ms | 29.348830 ms | **3.007641 ms** | **1.101131×** | 3/3 | 0.2881% |
| FP32 护栏 | 82.542185 ms | 76.713129 ms | **5.829057 ms** | **1.074877×** | 3/3 | 0.2037% |

## 解释边界

1. 单项、条件增量、leave-one-out 与交互项不是同一个量，不能相加后重复申报。
2. R1 用于完整机制归因；R2 是最终运行时选路的权威结论。
3. FP32 护栏中 K2 leave-one-out 为 2/3 同向，只用于“不退化”判断；最终默认精度的两张图均为 3/3，才支持删除 K2。
4. 精度结论不来自这些 100 tensor 速度报告，而由 HC-CV12 的 5,000 图完整 COCO 验证独立承担。

## 主要证据

- `HC-CV14-MULTI-VARIANT-ATTRIBUTION-R1.json`
- `HC-CV14-K2-LEAVE-ONE-OUT-R2.json`
- `HC-CV14-R1.manifest.txt`、`HC-CV14-R2.manifest.txt`
- `combo_r1/`、`combo_nok2_r2/` 的源码 patch、构建清单、静态库和 runner 哈希
- `attribution_r1/` 与 `k2_leave_one_out_r2/` 的所有原始逐轮报告
