# Winograd E2E Gap Analysis

Updated: 2026-06-17 11:35:36

## Conclusion

- Decision: `promote_current_winograd_patch_to_relaxed_industrial_gate`
- Yes, full Winograd convolution is still worth exploring, but only as a whole-branch optimization. The current evidence rejects isolated direct-conv replacement, simple `TILE_M` enlargement, and output-only fast-path promotion.
- Strict gate: `1.020x`; relaxed industrial gate: `1.015x`.
- Best current source-level Winograd variant is `winograd_input_output_n88` at `1.0163x`, with exact output equality.
- Under the relaxed gate, `winograd_input_output_n88` is promoted as the current Winograd candidate at `1.0163x`; under the strict gate it remains just short of `1.020x`.
- The traced Winograd branch costs `6.9886` ms/frame: input transform+pack `2.4065` ms/frame, GEMM+output `4.3553` ms/frame. We still need about `0.4761` ms/frame beyond the existing input-pack win.

## Why Microbench Gains Disappeared

1. The microbench timed a hot inner loop with warm cache, while NCNN E2E includes Mat allocation, workspace reuse, packing decisions, OpenMP scheduling, cache interference, layer dispatch, and final output writes.
2. The exact-shape direct kernels covered too little total graph time. Even a local loop win cannot beat the extra branch and integration cost when that shape is a small fraction of one frame.
3. First-layer `3->16` stride-2 convolution is a boundary problem. Replacing only the conv kernel keeps BGR/YUV conversion, letterbox, CHW tensor materialization, and first-layer reread, so the real fix is input-to-blob fusion.
4. NCNN's native fp16sa pack8/pack1to8 kernels are already tuned. A custom kernel must remove memory movement or cover multiple hot branches; only matching arithmetic is not enough.
5. The first tile override corrupted outputs until the `N=0` kernel transform layout and runtime `N>0` conv layout were made group-consistent. That bug is fixed; remaining gap is performance, not correctness.

## Current Source-Gate Results

| Variant | Baseline ms | Candidate ms | Speedup | Delta ms | Mean abs | Max abs | Cosine | Strict >=1.020 | Relaxed >=1.015 | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| direct3x3s2_all | 36.0774 | 36.5559 | 0.9869x | +0.4785 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| direct3x3s2_pack1to8 | 36.2577 | 36.6017 | 0.9906x | +0.3440 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| direct3x3s2_pack8 | 36.0795 | 36.2905 | 0.9942x | +0.2110 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| winograd_input_pack_only | 35.9505 | 35.7217 | 1.0064x | -0.2288 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_tile_m16_top2 | 36.1652 | 36.7209 | 0.9849x | +0.5557 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| winograd_tile_m32_top2 | 36.1794 | 38.9330 | 0.9293x | +2.7536 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| winograd_tile_n100_top1 | 36.3262 | 36.1693 | 1.0043x | -0.1569 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_input_pack_plus_tile_n100 | 36.1216 | 35.7063 | 1.0116x | -0.4153 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_output_pack8_inner | 35.9978 | 36.1696 | 0.9953x | +0.1718 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `reject_e2e_regression` |
| winograd_input_pack_tile_n100_output | 36.1283 | 35.5715 | 1.0157x | -0.5568 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `yes` | `positive_below_gate_hold` |
| winograd_input_output_n64 | 36.2019 | 35.6592 | 1.0152x | -0.5427 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `yes` | `positive_below_gate_hold` |
| winograd_input_output_n84 | 36.3364 | 35.8070 | 1.0148x | -0.5294 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_input_output_n88 | 36.2638 | 35.6807 | 1.0163x | -0.5831 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `yes` | `positive_below_gate_hold` |
| winograd_input_output_n92 | 36.0806 | 35.8385 | 1.0068x | -0.2421 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_input_output_n96 | 36.1593 | 35.6968 | 1.0130x | -0.4625 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_input_output_n108 | 36.3694 | 35.8822 | 1.0136x | -0.4872 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |
| winograd_input_output_n128 | 36.1432 | 35.7959 | 1.0097x | -0.3473 | 0.00000000 | 0.00000000 | 1.00000000 | `no` | `no` | `positive_below_gate_hold` |

## Problem Located

- The Winograd63 NCNN path is `input transform -> transpose/pack B -> GEMM -> output transform/store`.
- Our input-pack patch only attacks part of `input transform -> transpose/pack B`. It saved real time, but the larger unresolved side is `GEMM -> output transform/store`.
- Enlarging `TILE_M` from 8 to 16/32 preserved correctness but slowed E2E, which means NCNN's default 8-thread/cache balance is better on this Phytium CPU.
- Splitting `TILE_N=196` into `100/96` is exact and slightly positive; combined with blocked input-pack it is stable, but still not enough alone.
- The output pack8 interior fast path is exact but regresses when used alone, so its branch/function-call/code-size cost outweighs the removed boundary checks. When combined with input-pack and TILE_N, it slightly improves the best result, implying output/store work can help only as a bundled full-branch patch.
- The GEMM/cache sweep shows the best stable split is `TILE_N=88` for the `M=64,N=196,K=64` hot branch when bundled with input-pack and output fast path.

## Fix Direction

1. Stop isolated direct `3x3/s2` replacement as a mainline route. Keep it as negative evidence and move first-layer work to `YUV420p -> first Conv + SiLU -> blob2` fusion.
2. Promote `winograd_input_output_n88` as the current relaxed-gate Winograd candidate. Keep the strict-gate caveat in the report.
3. Do not continue output-only branch stripping. The next output-side attempt must remove a real intermediate memory stage or fuse with a specific hot shape instead of adding a helper call per tile.
4. Next full-branch Winograd attempt should prioritize broadening the `TILE_N=88` strategy to adjacent GEMM-heavy shapes, while keeping output/store changes only when bundled with input-pack/TILE_N.
5. For final promotion, report both the strict `1.020x` research gate and the relaxed `1.015x` industrial gate; the branch must keep exact output equality.

## Feasibility Bound

- First feasible broad scenario from the branch plan: top `3` Winograd shapes at about `1.20x` branch speedup.
- A single-shape patch is unlikely to be enough. We need either a broad top-3/top-4 implementation or a fusion that removes an intermediate memory stage.

## Artifacts

- JSON: `results/json/winograd_e2e_gap_analysis.json`
- CSV: `results/raw_csv/winograd_e2e_gap_analysis.csv`
- Diagnosis: `results/json/winograd_full_conv_diagnosis.json`
- Branch plan: `results/json/winograd_full_branch_plan.json`

