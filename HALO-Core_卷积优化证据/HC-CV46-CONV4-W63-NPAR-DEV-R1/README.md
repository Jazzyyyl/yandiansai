# HC-CV46 conv4 Winograd-F63 N-axis parallel screen

- Decision: `SELECT_T92_FOR_FORMAL`
- Selected candidate: `t92`
- Parent -> same-binary control median: `0.021300 ms`

## Candidate effects

| Route | Median saving (ms) | Trimmed saving (ms) | Wins | P95 median saving (ms) |
|---|---:|---:|---:|---:|
| t32 | -0.065200 | -0.041933 | 2/5 | 0.093200 |
| t48 | -2.420900 | -2.485667 | 0/5 | -2.666500 |
| t64 | 0.104400 | 0.179567 | 4/5 | -0.093400 |
| t92 | 0.234600 | 0.248033 | 5/5 | 0.313800 |

## Instrumented phase medians

| Route | TILE_N | Tasks | Input/pack (ms) | GEMM+output (ms) | Total (ms) |
|---|---:|---:|---:|---:|---:|
| c0 | 732 | 1 | 0.482810 | 0.429850 | 0.912580 |
| t32 | 32 | 23 | 0.202010 | 0.102160 | 0.303910 |
| t48 | 48 | 16 | 0.213820 | 0.125050 | 0.341560 |
| t64 | 64 | 12 | 0.213230 | 0.148350 | 0.359850 |
| t92 | 92 | 8 | 0.342770 | 0.110360 | 0.454950 |

## Global gates

- `correctness`: `True`
- `trace_geometry`: `True`
- `five_valid_blocks`: `True`
- `parent_c0_abs_median_lte_0p15`: `True`
