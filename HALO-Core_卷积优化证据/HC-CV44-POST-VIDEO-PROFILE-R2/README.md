# HC-CV44 conv2 晋级后卷积热点重剖析

- status: `PASS`
- decision: `PROFILE_ONLY_NO_SPEED_CLAIM`
- release mean / CV: `29.075567 ms / 0.197%`
- profile network / layer coverage: `30.668100 ms / 91.81%`
- release/profile output byte-identical: `True`

## Top convolutions

| Rank | Layer | Mean | Profile share | Calls | CV |
|---:|---|---:|---:|---:|---:|
| 1 | `conv_1` | 1.229233 ms | 4.01% | 300 | 23.439% |
| 2 | `conv_7` | 1.227900 ms | 4.00% | 300 | 24.718% |
| 3 | `conv_4` | 1.002067 ms | 3.27% | 300 | 7.616% |
| 4 | `conv_6` | 0.905367 ms | 2.95% | 300 | 21.166% |
| 5 | `conv_44` | 0.903200 ms | 2.95% | 300 | 28.051% |
| 6 | `conv_12` | 0.739467 ms | 2.41% | 300 | 11.823% |
| 7 | `conv_63` | 0.570367 ms | 1.86% | 300 | 6.345% |
| 8 | `conv_22` | 0.548867 ms | 1.79% | 300 | 30.397% |
| 9 | `conv_2` | 0.531667 ms | 1.73% | 300 | 30.513% |
| 10 | `conv_40` | 0.505733 ms | 1.65% | 300 | 32.338% |
| 11 | `conv_11` | 0.457467 ms | 1.49% | 300 | 12.124% |
| 12 | `conv_5` | 0.445033 ms | 1.45% | 300 | 12.481% |
| 13 | `conv_53` | 0.359067 ms | 1.17% | 300 | 13.924% |
| 14 | `conv_47` | 0.355000 ms | 1.16% | 300 | 10.896% |
| 15 | `conv_9` | 0.350900 ms | 1.14% | 300 | 5.394% |

## Boundary

The table ranks work only. No layer time or HC-CV41 difference is counted as a release-speed contribution.
