# Candidate Pruning Exploration

Updated: 2026-06-11 08:16:43

## Scope

- Candidate binary: `results/ablation/real_nms_candidates.bin`
- Samples: `20`
- Runs: `50`
- IoU: `0.45`
- Max keep: `300`

## Results

| Strategy | Pre-NMS Mean | Keep Mean | Mean ms | p95 ms | Retention | Speedup | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 388.2 | 77.6 | 2.3168 | 6.9680 | 1.0000 | 1.000x | ablation |
| topk_300 | 239.3 | 42.4 | 1.1438 | 2.0012 | 0.8171 | 2.026x | ablation |
| topk_500 | 290.2 | 52.8 | 1.4613 | 3.1958 | 0.8848 | 1.585x | ablation |
| topk_1000 | 372.5 | 73.9 | 2.1631 | 5.9842 | 0.9851 | 1.071x | ablation |
| score_0.01 | 155.3 | 25.2 | 0.7090 | 2.4296 | 0.3372 | 3.268x | ablation |
| score_0.05 | 85.0 | 11.7 | 0.3385 | 0.9286 | 0.1849 | 6.844x | ablation |
| dynamic_0.20_100_1000 | 103.6 | 15.0 | 0.3978 | 0.5304 | 0.4057 | 5.823x | ablation |
| dynamic_0.30_100_800 | 101.5 | 14.8 | 0.3930 | 0.5305 | 0.4050 | 5.895x | ablation |
| class_topk_20 | 129.9 | 29.2 | 0.7123 | 1.2376 | 0.5584 | 3.253x | ablation |

## Decision Rule

- A strategy is only a candidate for COCO validation if retention is at least 0.98 and NMS speedup is at least 1.20x.
- This benchmark is not an mAP proof. Passing rows must still run COCO subset-500/1000.
- If all rows fail retention or E2E contribution is small, keep candidate pruning as an ablation result.
