# HC-CV18 INT8 反量化→精确 SiLU 物理融合 R3

同一候选二进制仅切换图参数，避免代码布局差异冒充融合收益。

| Variant | Mean ms | CV | Paired save | Wins | Correctness | Decision |
|---|---:|---:|---:|---:|---|---|
| control | 28.770986 | 0.587% | — | — | parent byte-identical=True | frozen |
| conv11 | 28.748843 | 0.615% | 0.022143 ms | 4/7 | byte-identical=True | KEEP_COMPONENT |
| conv12 | 29.106200 | 2.070% | -0.335214 ms | 2/7 | byte-identical=True | DROP_SPEED |
| conv44 | 28.854757 | 0.508% | -0.083771 ms | 2/7 | byte-identical=True | DROP_SPEED |
| all | 28.614900 | 0.582% | 0.156086 ms | 5/7 | byte-identical=True | KEEP_COMBINED |

- selected_variant: `all`
- 数值口径：先按原路径完成 FP16 舍入，再在寄存器内执行同一 FP16 SiLU；禁止改用 FP32 SiLU。
- 归因：HALO-Core 自研；HC-CV17 的 upstream 收益不计入本项。
