# HC-CV20 分段 Concat→1×1 R1

父图 HC-CV19 R3 `highlow`；仅处理 5 个 pack8 FP16 对。

| Variant | Mean ms | CV | Median save | Trimmed mean save | Wins | Correctness | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| control | 28.523286 | 1.494% | — | — | — | parent | frozen |
| highres | 27.979700 | 2.499% | 0.730600 | 0.669360 | 6/7 | byte-identical=True | DROP |
| lowres | 28.633914 | 1.984% | 0.005600 | -0.046800 | 4/7 | byte-identical=True | DROP |
| all | 28.289700 | 1.893% | 0.212000 | 0.245120 | 6/7 | byte-identical=True | DROP |

- selected_variant: `None`
- 不创建 non-owning Mat 视图；输入 Mat 由 layer 调用期间的 bottom_blobs 持有。
- 全局 K 顺序与原 Concat 后连续张量完全一致。
