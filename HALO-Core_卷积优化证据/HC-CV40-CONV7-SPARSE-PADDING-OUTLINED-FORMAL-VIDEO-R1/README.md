# HC-CV40 conv7 outlined sparse-padding 正式完整视频门禁 R1

- status: `PASS`
- decision: `KEEP_VIDEO_CONV7_SPARSE`
- parent video decision: `KEEP_VIDEO_R2`
- fixed100: `KEEP_CONV7_SPARSE_FIXED100`
- contamination rule: `invalidate whole pair if either inference mean/p50 > 1.10`
- weighted inference save: `0.467249 ms`
- weighted inference speedup: `1.017084x`

| Scene | Parent infer | Candidate infer | Save | Wins | Complete speedup | P95 regression |
|---|---:|---:|---:|---:|---:|---:|
| hanoi_traffic | 27.160200 | 26.510633 | 0.649567 | 3/3 | 1.021297x | -2.288% |
| north_beach_roundabout | 28.180567 | 27.885433 | 0.295133 | 3/3 | 1.005511x | -0.461% |
| slovenska_street | 27.949600 | 27.427967 | 0.521633 | 3/3 | 1.008039x | -0.838% |
