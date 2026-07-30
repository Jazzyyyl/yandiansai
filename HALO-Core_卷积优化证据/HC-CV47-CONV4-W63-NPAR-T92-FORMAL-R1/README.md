# HC-CV47 conv4 Winograd-F63 T92 fixed100 formal R1

- Decision: `DROP_CONV4_W63_NPAR_T92_FIXED100`
- Frozen candidate: `TILE_N=92`, 8 N-axis tasks
- Valid restarts: `9/9`
- Invalid whole blocks retained: `0`

| Comparison | Median mean save | 20% trimmed save | Wins | Median P95 save |
|---|---:|---:|---:|---:|
| P->C0 | -0.078100 ms | -0.107386 ms | 1/9 | -0.218000 ms |
| P->candidate | 0.191700 ms | 0.166129 ms | 8/9 | -0.272000 ms |
| C0->candidate | 0.250700 ms | 0.269114 ms | 8/9 | 0.365800 ms |

## Gates

| Gate | Result |
|---|:---:|
| screen_selected_t92 | PASS |
| inherited_correctness_and_audits | PASS |
| fresh_fixed100_byte_identical | PASS |
| nine_valid_restarts | PASS |
| parent_vs_c0_abs_median_delta_le_0_15ms | PASS |
| candidate_vs_parent_median_saving_ge_0_15ms | PASS |
| candidate_vs_parent_trimmed_saving_ge_0_15ms | PASS |
| candidate_vs_parent_wins_ge_8_of_9 | PASS |
| candidate_vs_parent_p95_median_nonnegative | FAIL |
| candidate_vs_c0_median_saving_ge_0_15ms | PASS |
| candidate_vs_c0_trimmed_saving_ge_0_15ms | PASS |
| candidate_vs_c0_wins_ge_8_of_9 | PASS |
| candidate_vs_c0_p95_median_nonnegative | PASS |
| all_route_cv_le_1_5pct | PASS |
