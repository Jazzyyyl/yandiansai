# HC-CV41 HC-CV40 晋级后卷积热点重剖析

- status: `PASS`
- decision: `PROFILE_ONLY_NO_SPEED_CLAIM`
- release mean / CV: `29.820500 ms / 1.093%`
- profile network / layer coverage: `31.447000 ms / 91.92%`
- release/profile output byte-identical: `True`

## Top convolutions

| Rank | Layer | Mean | Profile share | Calls | CV |
|---:|---|---:|---:|---:|---:|
| 1 | `conv_2` | 1.316400 ms | 4.19% | 300 | 9.602% |
| 2 | `conv_7` | 1.212433 ms | 3.86% | 300 | 21.864% |
| 3 | `conv_1` | 1.212167 ms | 3.85% | 300 | 17.771% |
| 4 | `conv_4` | 0.973967 ms | 3.10% | 300 | 16.856% |
| 5 | `conv_6` | 0.956833 ms | 3.04% | 300 | 16.000% |
| 6 | `conv_44` | 0.893433 ms | 2.84% | 300 | 7.084% |
| 7 | `conv_12` | 0.754167 ms | 2.40% | 300 | 26.684% |
| 8 | `conv_63` | 0.603867 ms | 1.92% | 300 | 22.080% |
| 9 | `conv_22` | 0.547467 ms | 1.74% | 300 | 31.535% |
| 10 | `conv_40` | 0.486900 ms | 1.55% | 300 | 13.272% |
| 11 | `conv_11` | 0.458433 ms | 1.46% | 300 | 34.489% |
| 12 | `conv_5` | 0.448000 ms | 1.42% | 300 | 11.968% |
| 13 | `conv_53` | 0.371833 ms | 1.18% | 300 | 57.640% |
| 14 | `conv_9` | 0.359100 ms | 1.14% | 300 | 6.055% |
| 15 | `conv_47` | 0.347567 ms | 1.11% | 300 | 18.600% |

## Boundary

The table ranks work only. No layer time or HC-CV25 difference is counted as a release-speed contribution.
