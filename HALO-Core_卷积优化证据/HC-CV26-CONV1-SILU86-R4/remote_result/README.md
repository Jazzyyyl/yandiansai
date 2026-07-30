# HC-CV26 conv_1→silu_86 精确融合 R1

- 最终 fixed-100 决策：`DROP_BELOW_THRESHOLD`
- C0−F1 配对中位节省：`0.028500 ms/frame`
- C0−F1 20% 截尾均值节省：`0.071371 ms/frame`
- P−F1 配对中位节省：`-0.057700 ms/frame`
- F1 胜场：`6/9`
- C0/F1 重启均值 CV：`2.1865% / 1.9610%`

| 门禁 | 结果 |
|---|---|
| correctness_passed | PASS |
| profile_passed | PASS |
| c0_minus_f1_paired_median_ge_0_30_ms | FAIL |
| c0_minus_f1_trimmed_mean_ge_0_30_ms | FAIL |
| f1_wins_ge_8_of_9 | FAIL |
| c0_cv_le_1_5_percent | FAIL |
| f1_cv_le_1_5_percent | FAIL |
| paired_median_p95_save_nonnegative | PASS |
| c0_vs_p_median_regression_le_0_10_ms | PASS |
| p_minus_f1_paired_median_ge_0_20_ms | FAIL |
| p_minus_f1_trimmed_mean_ge_0_20_ms | FAIL |
