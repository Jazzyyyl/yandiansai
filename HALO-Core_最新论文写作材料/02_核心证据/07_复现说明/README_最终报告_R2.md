# HALO-Core final report R2

Status: **PASS**

2026-07-29 convolution/QAT follow-up: see [README_卷积优化增补_R2.md](README_卷积优化增补_R2.md). It is a separate same-protocol attribution package and does not overwrite or multiply the metrics below.

- Full-COCO PyTorch mAP50-95: 0.388576 (baseline 0.390315, retention 99.554%).
- Full-COCO NCNN mAP50-95: 0.389607.
- Production model+tail: 35.590 -> 32.152 ms (1.1069x).
- Strict-FP32 model+tail: 94.054 -> 82.370 ms (1.1418x).
- Complete annotated video: 58.480 -> 54.588 ms (1.0713x).
- Training: 50 actual epochs on 4 GPUs, 4.158 hours, 395.11 effective train images/s including full validation.

| Scene | Frames | Baseline mean | Candidate mean | Speedup | Baseline P95 | Candidate P95 | Candidate FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| hanoi_traffic | 1223 | 39.322 ms | 35.458 ms | 1.1090x | 42.286 ms | 38.229 ms | 28.202 |
| north_beach_roundabout | 1723 | 62.256 ms | 58.176 ms | 1.0701x | 75.274 ms | 71.387 ms | 17.189 |
| slovenska_street | 1353 | 70.987 ms | 67.311 ms | 1.0546x | 92.368 ms | 88.604 ms | 14.856 |

HC-VIDEO-R1 is retained as DROP because a single inference spike broke the p95, restart-CV and per-scene gates. HC-VIDEO-R2 changed only the preregistered environment stabilization and passed every gate.

The original PDF's proposed 100 actual epochs was superseded by the later 48-hour/four-GPU instruction. PPT and other presentation materials remain deferred by user instruction.
