# HC-CV44 conv2 shape-first outlined-H10 正式完整视频门禁 R1

- status: `FAIL`
- decision: `DROP_VIDEO_CONV2_SHAPE_FIRST`
- parent video decision: `KEEP_VIDEO_CONV7_SPARSE`
- fixed100: `KEEP_CONV2_SHAPE_FIRST_FIXED100`
- contamination rule: `invalidate whole pair if either inference mean/p50 > 1.10`
- weighted inference save: `0.705737 ms`
- weighted inference speedup: `1.026459x`

| Scene | Parent infer | Candidate infer | Save | Wins | Complete speedup | P95 regression |
|---|---:|---:|---:|---:|---:|---:|
| hanoi_traffic | 26.546367 | 25.815300 | 0.731067 | 3/3 | 1.023801x | -1.887% |
| north_beach_roundabout | 27.889100 | 27.195633 | 0.693467 | 3/3 | 1.013413x | -1.254% |
| slovenska_street | 27.481933 | 26.783467 | 0.698467 | 3/3 | 1.010360x | -0.882% |
