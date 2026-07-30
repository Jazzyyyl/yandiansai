# HC-CV18-A 分段 Concat+Quantize R1

父图 HC-CV19 R3 `highlow`；只消除 cat1/cat10 的 FP16 Concat 物化，量化尺度与数值规则不变。

| Variant | Mean ms | CV | Median save | Trimmed mean save | Wins | Correctness | Decision |
|---|---:|---:|---:|---:|---:|---|---|
| control | 28.360943 | 0.391% | — | — | — | parent | frozen |
| cat1 | 28.619900 | 0.438% | -0.306800 | -0.286340 | 1/7 | byte-identical=True | DROP_SPEED |
| cat10 | 27.642400 | 0.905% | 0.719300 | 0.710460 | 7/7 | byte-identical=True | KEEP_COMPONENT |
| both | 27.809371 | 0.229% | 0.562700 | 0.571220 | 7/7 | byte-identical=True | KEEP_COMPONENT |

- selected_variant: `cat10`
- FP16 分段直接量化到最终连续 INT8 张量；未改变权重、尺度、舍入、饱和或卷积内核。
