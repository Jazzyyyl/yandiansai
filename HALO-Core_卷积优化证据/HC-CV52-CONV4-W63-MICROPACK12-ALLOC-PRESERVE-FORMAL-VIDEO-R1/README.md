# HC-CV52 conv4 Winograd-F63 allocation-preserved micro-pack12 正式完整视频门禁 R1

- status: `FAIL`
- decision: `DROP_VIDEO_CONV4_W63_MICROPACK12_ALLOC`
- parent video decision: `KEEP_VIDEO_CONV2_SHAPE_FIRST`
- fixed100: `KEEP_CONV4_W63_MICROPACK12_ALLOC_FIXED100`
- contamination rule: `invalidate whole pair if either inference mean/p50 > 1.10`
- weighted inference save: `0.267743 ms`
- weighted inference speedup: `1.010291x`

| Scene | Parent infer | Candidate infer | Save | Wins | Complete speedup | P95 regression |
|---|---:|---:|---:|---:|---:|---:|
| hanoi_traffic | 25.409133 | 25.197133 | 0.212000 | 3/3 | 1.008241x | -0.634% |
| north_beach_roundabout | 26.923433 | 26.483067 | 0.440367 | 3/3 | 1.009042x | -0.822% |
| slovenska_street | 26.261133 | 26.162833 | 0.098300 | 2/3 | 0.998913x | 0.406% |
