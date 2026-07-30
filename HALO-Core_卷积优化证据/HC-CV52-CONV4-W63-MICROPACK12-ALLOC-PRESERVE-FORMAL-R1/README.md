# HC-CV52 conv4 Winograd-F63 allocation-preserved micro-pack12 formal R1

- Decision: `KEEP_CONV4_W63_MICROPACK12_ALLOC_FIXED100`
- Frozen candidate: `TILE_N=92`, 8 N-axis tasks, micro-pack N=12, original scratch allocation preserved
- Valid restarts: `9/9`
- Invalid whole blocks retained: `0`

| Comparison | Median mean save | 20% trimmed save | Wins | Median P95 save |
|---|---:|---:|---:|---:|
| P->C0 | 0.020800 ms | 0.032957 ms | 5/9 | 0.185400 ms |
| P->candidate | 0.478200 ms | 0.470700 ms | 9/9 | 0.518800 ms |
| C0->candidate | 0.457400 ms | 0.452957 ms | 9/9 | 0.333400 ms |

## Gates

| Gate | Result |
|---|:---:|
| screen_selected_alloc_preserved_micropack12 | PASS |
| inherited_correctness_and_audits | PASS |
| fresh_fixed100_byte_identical | PASS |
| nine_valid_restarts | PASS |
| parent_vs_c0_abs_median_delta_le_0_15ms | PASS |
| candidate_vs_parent_median_saving_ge_0_15ms | PASS |
| candidate_vs_parent_trimmed_saving_ge_0_15ms | PASS |
| candidate_vs_parent_wins_ge_8_of_9 | PASS |
| candidate_vs_parent_p95_median_nonnegative | PASS |
| candidate_vs_c0_median_saving_ge_0_15ms | PASS |
| candidate_vs_c0_trimmed_saving_ge_0_15ms | PASS |
| candidate_vs_c0_wins_ge_8_of_9 | PASS |
| candidate_vs_c0_p95_median_nonnegative | PASS |
| all_route_cv_le_1_5pct | PASS |
