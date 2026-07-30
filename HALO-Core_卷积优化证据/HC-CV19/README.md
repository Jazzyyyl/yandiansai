# HC-CV19 精确 SiLU 尾声最终目标复测 R3

| Variant | Mean ms | CV | Median save | Trimmed mean save | Wins | Decision |
|---|---:|---:|---:|---:|---:|---|
| control | 28.948511 | 1.649% | — | — | — | frozen |
| highlow | 28.581900 | 1.236% | 0.351400 | 0.384286 | 8/9 | KEEP |
| all | 28.687744 | 2.147% | 0.407400 | 0.423143 | 8/9 | DROP |

- selected_variant: `highlow`
- 所有候选输出必须逐字节一致；选择不依赖单个极端重启。
