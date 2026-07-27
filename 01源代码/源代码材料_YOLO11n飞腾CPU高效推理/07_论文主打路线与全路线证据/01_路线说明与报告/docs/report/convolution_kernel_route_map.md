# Convolution Kernel Optimization Route Map

Updated: 2026-06-17 09:09:30

## Scope Correction

This route answers one question: can `Convolution kernels` themselves still be optimized on the Phytium AArch64 CPU?

- `AOR / Arm Optimized Routines` is not a convolution accelerator. It remains useful for `exp/sigmoid/softmax/DFL decode` fast-math only.
- `OpenBLAS` is not a direct convolution backend. It can only help GEMM-like subproblems, while convolution still needs im2col, packing, layout bridges, and shape-specific scheduling.
- The real convolution routes are `NCNN native conv kernels`, selected `ACL conv kernels`, and our own `NCNN source-level exact-shape microkernels`.

## Current Evidence

| Finding | Evidence | Meaning |
|---|---|---|
| Conv is the largest hotspot | `24.6778 ms/frame`, `51.89%` of video E2E | Highest optimization priority |
| NCNN conv is already optimized | ARM NEON, multicore, fp16, pack8 paths are already active | Generic hand-written NEON is unlikely to win globally |
| SGEMM branch dominates | `fp16sa_sgemm` is `57.66%` of exact conv branch time | 1x1 / im2col / BT packing is a valid target |
| Winograd branch is second | `fp16sa_winograd63` is `24.51%` | 3x3/s1 Winograd is the next source-level target |
| ACL replacement did not win | top-shape ACL F16 microbench lost to NCNN branch mean | No whole-backend replacement |
| 1x1 microkernel is correct but narrow | tensor `1.0136x`, video `1.0093x`, output exact | Keep as innovation ablation, not final default |
| 1x1 microkernel coverage is quantified | hit profile: `1.5786 ms/infer`, `4.43%` of candidate inference | Need broader coverage for bigger E2E gains |
| Winograd63 has a clearer lead | input-split profile decision: `probe_input_transform_pack_fusion_first` | Focus on transform-to-BT fused pack, not blind GEMM rewrite |
| Naive fused Winograd input pack is rejected | fused-scatter is exact but only `0.2851x-0.6568x` vs NCNN baseline | Fusion must avoid scalar scatter |
| Blocked local Winograd input pack is positive on selected shapes | exact output, up to `2.4535x` branch input-pack speedup | Promote selected shapes to NCNN source candidate gate |
| NCNN source integration is correct but below mainline gate | tensor E2E `35.9505 -> 35.7217 ms`, `1.0064x`, output exact | Keep as innovation ablation; not final default |
| 3x3/s2 direct branch has selective upside but fails source gates | custom NEON direct microbench: first layer `3.1516x`, `322x322 16->32` `1.1727x`; combined source gate `0.9869x`, pack1to8-only `0.9906x`, pack8-only `0.9942x` | Close isolated direct kernel route; revisit only as preprocess+first-conv fusion |

## Library Fit

| Candidate | Conv value | Current decision |
|---|---|---|
| NCNN native kernels | High. Current mainline and already optimized for ARM. | Continue source-level exact-shape experiments. |
| Arm Compute Library / ACL | Medium in theory. It has GeMM, Winograd, FFT, Direct, and indirect-GeMM convolution algorithms. | Hold after our top-shape F16 microbench lost to NCNN. |
| OpenBLAS | Low-to-medium indirect value. GEMM only. | Do not replace NCNN. Use only if a custom im2col+GEMM path is justified. |
| AOR | No direct conv value. | Keep for DFL/activation fast-math only. |
| Custom NCNN microkernel | Medium technical value. | Keep as innovation evidence; broaden only with gates. |

## Research Alignment

- Winograd minimal filtering is the correct algorithm family for small `3x3/s1` convolution; this supports focusing on NCNN's `fp16sa_winograd63` path rather than generic direct convolution.
- Arm Compute Library exposes multiple convolution algorithms (`GEMM`, `Winograd`, `FFT`, `Direct`, `indirect-GEMM`), so ACL is a valid comparison backend but not automatically better than NCNN for our exact shapes.
- Recent ARM Winograd work emphasizes fusing the three stages, vectorizing data layout, and reducing memory movement. Our `B_tile -> BT_tile` experiment is aligned with that literature, but the scalar-scatter prototype shows that direct fusion must preserve contiguous/vector stores.

## P1: 1x1 Microkernel

Goal: move from `1.0136x` tensor E2E toward `>=1.02x`.

Current hit coverage:

| Rank | Shape | Calls/infer | ms/infer | Inference share | Priority |
|---:|---|---:|---:|---:|---|
| 1 | `80x80 80->80` | 2.00 | 0.6858 | 1.92% | keep/tune |
| 2 | `80x80 96->128` | 1.00 | 0.5013 | 1.41% | keep/tune |
| 3 | `160x160 32->32` | 1.00 | 0.3915 | 1.10% | keep/tune |

Interpretation: even a perfect replacement for these hit shapes affects only about `4.43%` of candidate inference time. This explains why tensor/video E2E gains are positive but small.

Next:

1. Keep hit counters as an optional gate artifact.
2. Expand shape coverage only when standalone microbench is positive and model-level hit count is meaningful.
3. Do not promote to default unless tensor E2E reaches `>=1.02x` and video E2E remains positive.

## P2: Winograd63 Transform-To-BT Fused Pack

Goal: attack the `fp16sa_winograd63` branch without treating AOR as a conv accelerator.

Current decision: `probe_input_transform_pack_fusion_first`.

Input-split result: the input stage is not just math transform. Transpose-pack is often about half of input-stage work, so the first useful source patch should try to write transformed values directly into the packed `BT_tile` layout, avoiding the intermediate `B_tile` write/read path.

Prototype results:

- Fused-scatter writer reproduced NCNN's packed `BT_tile` exactly (`max_abs_error=0`) but was slower than NCNN's current transform+pack path (`0.2851x-0.6568x`), so scalar scatter is rejected.
- Blocked-local-pack computes a `jj` tile block, uses NEON transpose stores, and writes the `BT_tile` segment contiguously. It also matched baseline exactly and promoted three shape classes:
  - `82x82x32`, `N/K=196/32`: `2.4535x`
  - `162x162x16`, `N/K=729/16`: `2.3181x`
  - `22x22x64`, `N/K=16/64`: `1.4165x`
- Two tested classes remain rejected: `82x82x64`, `N/K=196/64` (`0.7775x`) and `42x42x64`, `N/K=49/64` (`0.6395x`).
- Isolated NCNN source integration succeeded for promoted exact shapes. Tensor E2E remained bit-exact (`mean_abs=0`, `max_abs=0`, `cosine=1.0`) and improved `35.9505 -> 35.7217 ms` (`1.0064x`). This is below the `1.02x` mainline gate, so it is retained as a deep source-code optimization ablation, not a final default.

Hot examples:

| Rank | Shape | in->out | Branch ms | Input wall ms | Input work split | GEMM+Output wall ms |
|---:|---|---|---:|---:|---|---:|
| 1 | `82x82x8`, pack8 | `64->64` | 269.8120 | 82.0079 | transform 45.98% / pack 54.02% | 184.2560 |
| 2 | `22x22x8`, pack8 | `64->64` | 269.3410 | 68.2876 | transform 45.21% / pack 54.79% | 188.6110 |
| 3 | `162x162x2`, pack8 | `16->8` | 181.2620 | 91.6732 | transform 56.45% / pack 43.55% | 87.1612 |
| 4 | `82x82x4`, pack8 | `32->16` | 151.7640 | 72.9817 | transform 49.61% / pack 50.39% | 73.8941 |

Prototype order:

1. Completed: fused-scatter prototype for `82x82 64`, `22x22 64`, `162x162 16`, `82x82 32`, and `42x42 64`. Correct but rejected due scalar scatter overhead.
2. Completed: blocked-local-pack prototype with NEON transpose stores. It promoted `82x82x32`, `162x162x16`, and `22x22x64`.
3. Completed: injected blocked-local-pack only for promoted exact shapes into an isolated NCNN source tree and ran tensor consistency + tensor E2E gate.
4. Hold: tensor E2E is positive but only `1.0064x`, below `1.02x`; do not run full video/COCO gates unless a broader shape set or GEMM-side fusion increases tensor E2E first.

Gate:

- Branch microbench `>=1.10x`.
- Tensor E2E `>=1.02x`.
- Output drift within fp16 tolerance.
- If promoted, run video E2E and COCO subset smoke.

## P3: 3x3 Stride-2 Direct Probe

Goal: target direct downsample conv only after P2.

Candidate shapes:

- `322x322 16->32 3x3/s2`
- `162x162 64->64 3x3/s2`

Microbench result:

| Shape | Layout | NCNN ms | Custom ms | Speedup | Numeric | Decision |
|---|---|---:|---:|---:|---|---|
| `642x642 3->16 3x3/s2` | pack1to8 | 0.8505 | 0.2699 | 3.1516x | mean_abs 0.009484 / max_abs 0.057678 | promote |
| `322x322 16->32 3x3/s2` | pack8 | 0.7848 | 0.6693 | 1.1727x | exact | promote |
| `82x82 128->128 3x3/s2` | pack8 | 0.8797 | 1.3420 | 0.6555x | exact | reject |
| `42x42 128->128 3x3/s2` | pack8 | 0.2883 | 0.3323 | 0.8677x | exact | reject |
| `162x162 64->64 3x3/s2` | pack8 | 0.7795 | 1.6554 | 0.4709x | exact | reject |

Source integration gate:

| Metric | Baseline | Candidate | Result |
|---|---:|---:|---|
| Tensor E2E mean ms | 36.0774 | 36.5559 | 0.9869x |
| Output diff | 0.000000 mean_abs | 0.000000 max_abs | cosine 1.000000 |
| Decision | - | - | `reject_e2e_regression` |

Split source gates:

| Candidate | Patched shape | Speedup | Decision |
|---|---|---:|---|
| `pack1to8-only` | `642x642 3->16` first layer | 0.9906x | reject |
| `pack8-only` | `322x322 16->32` downsample | 0.9942x | reject |

Interpretation:

- This validates that `3x3/s2` is not a uniform target. Large low-channel downsample layers can benefit from a narrow direct kernel, while higher-channel shapes are already better handled by NCNN's existing kernels.
- The first layer is the most interesting branch because it connects to the earlier YUV direct/preprocess work and avoids a costly generic pack1to8 path, but the current source-level insertion does not survive model-level E2E.
- The negative gates are important: they show why microbench-only convolution claims are unsafe. Even branch-positive exact shapes can be erased by NCNN scheduling, allocation, surrounding layout, instruction-cache pressure, or measurement noise at model scope.
- AOR is not part of this route; this is a convolution-kernel source-level experiment.

Gate rule:

- Branch speedup `>=1.08x`.
- Tensor E2E `>=1.02x`.
- Output drift within industrial fp16 tolerance. The first-layer pack1to8 row has non-zero drift from operation/order differences, so it must pass COCO subset before mainline consideration.
- Combined and split candidates all fail tensor E2E, so do not run video/COCO for this patch. Future work should only revisit P3 if it fuses first-layer preprocessing + convolution or removes a full layout/data-movement stage.

## Stop Rules

Stop or downgrade a conv-kernel branch when:

- it improves only microbench but not tensor E2E;
- it changes output beyond fp16 tolerance;
- it needs broad backend migration or layout bridges;
- it overlaps with model-structure optimization that removes the same convolution work entirely.

## Current Conclusion

Convolution kernels still have optimization room, but not through generic library swapping. NCNN is already strong; AOR does not cover conv; ACL whole-backend replacement is not supported by our measurements. The latest Winograd experiments proved the `BT_tile` layout, rejected scalar scatter, found a positive blocked-local-pack path for three exact shapes, and completed an isolated NCNN source integration. The integration is exact and slightly faster (`1.0064x`) but below the mainline gate. The `3x3/s2` direct probe found two branch-positive exact shapes, but the combined and split isolated source gates all regressed while remaining output-exact. Therefore P3 is closed as a source-level negative ablation for now. The only worthwhile revisit is a fused first-layer preprocess+conv path or model-structure reduction that removes the same downsample work.

