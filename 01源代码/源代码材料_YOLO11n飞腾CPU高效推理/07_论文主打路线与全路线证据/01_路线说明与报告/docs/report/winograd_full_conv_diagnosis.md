# Winograd Full-Convolution Diagnosis

Updated: 2026-06-17 10:12:39

## Key Finding

- The existing Winograd patch is correct but too narrow: it optimizes part of the input transform/pack stage, not the full Winograd convolution branch.
- Traced Winograd hot branches cost about `6.9886` ms/frame. Input transform+pack accounts for `2.4065` ms/frame, while GEMM+output accounts for `4.3553` ms/frame.
- The blocked input-pack source gate saves `0.2288` ms/frame (`1.0064x`). A `1.02x` gate needs about `0.7049` ms/frame, leaving another `0.4761` ms/frame to find.

## Hot Winograd Shapes

| Rank | Shape | Branch ms/f | Input ms/f | GEMM+Output ms/f | Input share | GEMM+Output share | Recommendation |
|---|---|---|---|---|---|---|---|
| 1 | `82x82x8:pack8:in64:out64` | 1.3491 | 0.4100 | 0.9213 | 30.4% | 68.3% | `probe_input_transform_pack_fusion` |
| 2 | `22x22x8:pack8:in64:out64` | 1.3467 | 0.3414 | 0.9431 | 25.4% | 70.0% | `probe_input_transform_pack_fusion` |
| 3 | `162x162x2:pack8:in16:out8` | 0.9063 | 0.4584 | 0.4358 | 50.6% | 48.1% | `probe_input_transform_pack_fusion` |
| 4 | `82x82x4:pack8:in32:out16` | 0.7588 | 0.3649 | 0.3695 | 48.1% | 48.7% | `probe_input_transform_pack_fusion` |
| 5 | `42x42x8:pack8:in64:out32` | 0.4740 | 0.1851 | 0.2662 | 39.1% | 56.2% | `probe_input_transform_pack_fusion` |
| 6 | `162x162x1:pack8:in8:out16` | 0.4443 | 0.1648 | 0.2705 | 37.1% | 60.9% | `probe_input_transform_kernel_tuning` |
| 7 | `42x42x4:pack8:in32:out32` | 0.4141 | 0.1318 | 0.2503 | 31.8% | 60.5% | `probe_input_transform_pack_fusion` |
| 8 | `42x42x16:pack8:in128:out64` | 0.3850 | 0.0834 | 0.2931 | 21.7% | 76.1% | `probe_winograd_gemm_tile_or_structure_reduction` |

## Direct 3x3/s2 Source Gates

| Gate | Baseline ms | Candidate ms | Speedup | Delta ms | Decision |
|---|---|---|---|---|---|
| ncnn_direct3x3s2_gate.json | 36.0774 | 36.5559 | 0.9869x | +0.4785 | reject_e2e_regression |
| ncnn_direct3x3s2_pack1to8_gate.json | 36.2577 | 36.6017 | 0.9906x | +0.3440 | reject_e2e_regression |
| ncnn_direct3x3s2_pack8_gate.json | 36.0795 | 36.2905 | 0.9942x | +0.2110 | reject_e2e_regression |

## Root Causes

1. Microbench scope was too small. It timed hot loops with warm data, while NCNN E2E includes layer dispatch, Mat allocation, packing checks, cache state, and OpenMP scheduling.
2. Exact-shape direct kernels only cover a small part of the model. Their standalone savings are not large enough to dominate graph-level overhead and branch-code cost.
3. The first `3->16` stride-2 layer is a boundary problem. Replacing only the conv kernel still leaves YUV/BGR decode, letterbox, CHW materialization, and the first input reread in place.
4. NCNN's native fp16sa pack8 kernels are already strong. A handwritten direct kernel must either remove a data movement stage or cover a much larger hot branch to win.
5. The Winograd blocked input-pack patch gave a positive E2E signal because it targets a real memory-layout stage, but it leaves the larger GEMM+output half untouched.

## Fix Strategy

- Close isolated `3x3/s2` conv replacement as a mainline route. Keep it only as evidence for the first-layer fusion lower bound.
- Continue K2 only as `YUV420p -> first Conv + SiLU -> blob2`, using the true tail subgraph. This removes a boundary instead of swapping one NCNN kernel for another.
- Continue Winograd only as a full-branch experiment: input transform + packed B layout + GEMM tile + output transform/store. The next implementation must reduce materialized intermediate traffic, not only optimize one transform loop.
- Add branch-level gates before model-level gates: selected Winograd branch `>=1.15x`, tensor E2E `>=1.02x`, output exact or within fp16 tolerance.
- If full-branch Winograd cannot save at least the remaining E2E budget, stop it as a rigorous negative result and move effort back to model-structure reductions.

## Next Experiment Contract

1. Select two shapes first: `82x82x8:in64:out64` and `162x162x2:in16:out8`. They represent the high-GEMM and high-input-wall cases.
2. Build an isolated NCNN-style full Winograd branch microbench that includes allocator/workspace, packing checks, OpenMP schedule, input transform, GEMM, output transform, bias/activation, and final store.
3. Prototype output-transform fusion first for the `162x162x2` case, because output work is a large fraction there.
4. Prototype GEMM tile/cache tuning for `82x82x8`, because GEMM dominates there.
5. Promote only if branch and tensor E2E both pass. A microbench-only win is no longer enough.

## Artifacts

- JSON: `results/json/winograd_full_conv_diagnosis.json`
- CSV: `results/raw_csv/winograd_full_conv_diagnosis_shapes.csv`
- Source profile: `results/json/ncnn_winograd_inputsplit_profile.json`
- Blocked gate: `results/json/ncnn_winograd_blocked_gate.json`

