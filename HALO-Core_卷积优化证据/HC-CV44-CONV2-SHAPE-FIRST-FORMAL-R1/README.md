# HC-CV44 shape-first outlined conv2 fixed100 formal R1

- decision: `KEEP_CONV2_SHAPE_FIRST_FIXED100`
- selected: `shape_first_outlined_h10` (`tile_rows=10`, `no_pad=1`, `reservation=1`)
- valid restarts: `9/9`
- invalid whole blocks retained: `0`

| Comparison | Median mean save | 20% trimmed save | Wins | Median P95 save |
|---|---:|---:|---:|---:|
| P鈫扖0 | -0.004900 ms | -0.006329 ms | 4/9 | -0.149700 ms |
| P鈫扖andidate | 0.812600 ms | 0.823129 ms | 9/9 | 0.551500 ms |
| C0鈫扖andidate | 0.823700 ms | 0.825971 ms | 9/9 | 0.700200 ms |

## Gates

| Gate | Result |
|---|:---:|
| screen_selected_candidate | PASS |
| trace_and_disassembly_pass | PASS |
| all_registered_outputs_byte_identical | PASS |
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
