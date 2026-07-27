# P36 Bottleneck Map

Updated: 2026-06-11 17:21:34

## Purpose

This report fixes the next optimization search space. A candidate must either improve the accepted 576 speed profile or preserve 640 accuracy while reducing native E2E latency.

## Current Pareto Baseline

| Profile | Input | Status | Total GMACs | Conv GMACs | Conv Layers | Swish Layers | Safe Conv->Swish | mAP50 | mAP50-95 | Native ms | FPS |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p640 | 640 | measured | 1.6670 | 1.6653 | 81 | 77 | 71 | 0.5464 | 0.3903 | 36.948 | 27.07 |
| p576 | 576 | measured | 1.3538 | 1.3525 | 81 | 77 | 71 | 0.5318 | 0.3780 | 28.681 | 34.87 |

## FastSiLU Candidate Layers

### p640

| Rank | Layer | Pair | Shape | Kernel | Stride | GMACs |
|---:|---|---|---|---:|---:|---:|
| 1 | conv_9 | silu_93 | 160x160x64 -> 80x80x64 | 3 | 2 | 0.2359 |
| 2 | conv_14 | silu_98 | 80x80x128 -> 40x40x128 | 3 | 2 | 0.2359 |
| 3 | conv_4 | silu_88 | 320x320x16 -> 160x160x32 | 3 | 2 | 0.1180 |
| 4 | conv_24 | silu_108 | 40x40x128 -> 20x20x256 | 3 | 2 | 0.1180 |
| 5 | conv_8 | silu_92 | 160x160x48 -> 160x160x64 | 1 | 1 | 0.0786 |
| 6 | conv_13 | silu_97 | 80x80x96 -> 80x80x128 | 1 | 1 | 0.0786 |
| 7 | conv_35 | silu_119 | 20x20x512 -> 20x20x256 | 1 | 1 | 0.0524 |
| 8 | conv_3 | silu_87 | 640x640x3 -> 320x320x16 | 3 | 2 | 0.0442 |
| 9 | conv_23 | silu_107 | 40x40x192 -> 40x40x128 | 1 | 1 | 0.0393 |
| 10 | conv_33 | silu_117 | 20x20x384 -> 20x20x256 | 1 | 1 | 0.0393 |

### p576

| Rank | Layer | Pair | Shape | Kernel | Stride | GMACs |
|---:|---|---|---|---:|---:|---:|
| 1 | conv_9 | silu_93 | 144x144x64 -> 72x72x64 | 3 | 2 | 0.1911 |
| 2 | conv_14 | silu_98 | 72x72x128 -> 36x36x128 | 3 | 2 | 0.1911 |
| 3 | conv_4 | silu_88 | 288x288x16 -> 144x144x32 | 3 | 2 | 0.0956 |
| 4 | conv_24 | silu_108 | 36x36x128 -> 18x18x256 | 3 | 2 | 0.0956 |
| 5 | conv_8 | silu_92 | 144x144x48 -> 144x144x64 | 1 | 1 | 0.0637 |
| 6 | conv_13 | silu_97 | 72x72x96 -> 72x72x128 | 1 | 1 | 0.0637 |
| 7 | conv_35 | silu_119 | 18x18x512 -> 18x18x256 | 1 | 1 | 0.0425 |
| 8 | conv_3 | silu_87 | 576x576x3 -> 288x288x16 | 3 | 2 | 0.0358 |
| 9 | conv_23 | silu_107 | 36x36x192 -> 36x36x128 | 1 | 1 | 0.0319 |
| 10 | conv_33 | silu_117 | 18x18x384 -> 18x18x256 | 1 | 1 | 0.0319 |

## INT8 Viability Candidate Shapes

### p640

| Rank | Layer | Pair | Shape | Kernel | Stride | GMACs |
|---:|---|---|---|---:|---:|---:|
| 1 | conv_9 |  | 160x160x64 -> 80x80x64 | 3 | 2 | 0.2359 |
| 2 | conv_14 |  | 80x80x128 -> 40x40x128 | 3 | 2 | 0.2359 |
| 3 | conv_4 |  | 320x320x16 -> 160x160x32 | 3 | 2 | 0.1180 |
| 4 | conv_24 |  | 40x40x128 -> 20x20x256 | 3 | 2 | 0.1180 |
| 5 | conv_8 |  | 160x160x48 -> 160x160x64 | 1 | 1 | 0.0786 |
| 6 | conv_13 |  | 80x80x96 -> 80x80x128 | 1 | 1 | 0.0786 |
| 7 | conv_35 |  | 20x20x512 -> 20x20x256 | 1 | 1 | 0.0524 |
| 8 | conv_3 |  | 640x640x3 -> 320x320x16 | 3 | 2 | 0.0442 |

### p576

| Rank | Layer | Pair | Shape | Kernel | Stride | GMACs |
|---:|---|---|---|---:|---:|---:|
| 1 | conv_9 |  | 144x144x64 -> 72x72x64 | 3 | 2 | 0.1911 |
| 2 | conv_14 |  | 72x72x128 -> 36x36x128 | 3 | 2 | 0.1911 |
| 3 | conv_4 |  | 288x288x16 -> 144x144x32 | 3 | 2 | 0.0956 |
| 4 | conv_24 |  | 36x36x128 -> 18x18x256 | 3 | 2 | 0.0956 |
| 5 | conv_8 |  | 144x144x48 -> 144x144x64 | 1 | 1 | 0.0637 |
| 6 | conv_13 |  | 72x72x96 -> 72x72x128 | 1 | 1 | 0.0637 |
| 7 | conv_35 |  | 18x18x512 -> 18x18x256 | 1 | 1 | 0.0425 |
| 8 | conv_3 |  | 576x576x3 -> 288x288x16 | 3 | 2 | 0.0358 |

## Structure-Level Candidates

| Profile | Layer | Type | Shape | Priority | Reason |
|---|---|---|---|---|---|
| p640 | matmul_175 | MatMul | 20x20x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p640 | softmax_1 | Softmax | 20x20x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p640 | matmultransb_0 | MatMul | 20x20x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p640 | softmax_2 | Softmax | 20x20x64 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p576 | matmul_175 | MatMul | 18x18x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p576 | softmax_1 | Softmax | 18x18x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p576 | matmultransb_0 | MatMul | 18x18x256 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |
| p576 | softmax_2 | Softmax | 18x18x64 | exploratory | Only continue if bypass/lightweight replacement gives >=3% native E2E speedup. |

## Execution Decisions

1. Run P37 INT8 viability before any mixed-precision COCO evaluation. If top Conv shapes do not pass the low-level gate, mixed precision stops as a negative result.
2. Run P38/P39 FastSiLU next because 77 Swish layers and 71 safe Conv->Swish pairs make activation approximation the strongest bottom-operator innovation target.
3. Keep C2PSA/attention replacement exploratory. Static GMAC contribution is not dominant, so it requires a measured speed lower bound before training or distillation.
4. Any positive result must beat or extend the current 640/576 Pareto frontier, not only improve a local microbenchmark.

## Evidence

- Raw JSON: `results/json/bottleneck_map.json`
- Target CSV: `results/raw_csv/bottleneck_map_targets.csv`

