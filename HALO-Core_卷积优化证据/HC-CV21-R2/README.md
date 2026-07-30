# HC-CV21 所有权感知 Slice 视图 R1

ASan 并行 extractor 压测：1000 次，失败 0。

| Variant | Mean ms | CV | Median save | Trimmed mean save | Wins | Correctness | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| control | 27.725186 | 2.101% | — | — | — | parent | frozen |
| top2 | 27.940714 | 2.333% | 0.009800 | -0.044220 | 4/7 | byte-identical=True | DROP_SPEED_OR_SAFETY |
| top5 | 28.217886 | 3.380% | -0.229800 | -0.409660 | 2/7 | byte-identical=True | DROP_SPEED_OR_SAFETY |
| all9 | 26.648329 | 1.854% | 1.023200 | 1.010040 | 6/7 | byte-identical=True | DROP_SPEED_OR_SAFETY |

- selected_variant: `None`
- split_1 因 axis=1 且进入 Permute/MatMul，明确排除。
- 速度只来自 release 构建；ASan 数值不进入速度表。
