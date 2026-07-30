# HC-CV24 三因子全组合归因 R1

- selected_variant: `a0_b1_c1`
- HC-CV23 tile/unroll: `6/1`
- 负的 latency effect / 正的 saving effect 表示有利。

| Variant | Mean ms | CV | Median save vs 000 | Wins | Decision |
|---|---:|---:|---:|---:|---|
| a0_b0_c0 | 28.718060 | 0.628% | — | — | BASELINE |
| a0_b0_c1 | 27.957620 | 0.251% | 0.716800 | 5/5 | ELIGIBLE_FINALIST |
| a0_b1_c0 | 28.479060 | 0.525% | 0.132800 | 5/5 | ELIGIBLE_FINALIST |
| a0_b1_c1 | 27.396520 | 0.244% | 1.289800 | 5/5 | ELIGIBLE_FINALIST |
| a1_b0_c0 | 29.118200 | 4.058% | 0.177200 | 3/5 | NOT_FINALIST |
| a1_b0_c1 | 27.828680 | 0.554% | 0.845200 | 5/5 | ELIGIBLE_FINALIST |
| a1_b1_c0 | 28.227780 | 0.311% | 0.482200 | 5/5 | ELIGIBLE_FINALIST |
| a1_b1_c1 | 27.493100 | 0.530% | 1.278200 | 5/5 | ELIGIBLE_FINALIST |

| Contrast | Latency effect ms | Saving effect ms |
|---|---:|---:|
| A | 0.029125 | -0.029125 |
| B | -0.506525 | 0.506525 |
| C | -0.966795 | 0.966795 |
| AB | -0.106475 | 0.106475 |
| AC | -0.045305 | 0.045305 |
| BC | 0.058185 | -0.058185 |
| ABC | 0.219235 | -0.219235 |
