# Convolution Kernel Optimization Audit

Updated: 2026-06-17 09:09:30

## Executive Conclusion

- Current selected route E2E: `47.5572` ms/frame.
- Convolution kernels are the largest hotspot: `24.6778` ms/frame, `51.89%` of E2E.
- Layout copy microbench decision: `hold_copy_microkernel_mixed_prioritize_real_ncnn_patch_gate`; manual NEON copy is local/mixed, not the main optimization route.
- NCNN native default is still the best convolution option in the corrected option matrix: `36.0515` ms; best observed mode=`native_default`, speedup=`1.0000x`.
- Branch-level profiling is now available: `fp16sa_sgemm` dominates at `58.24%` of algorithm branch time, followed by `fp16sa_winograd63` at `24.50%`.
- ACL FP16 top-shape microbench was executed and did not beat NCNN branch mean on any representative shape; decision=`reject_acl_as_general_conv_replacement_prioritize_ncnn_or_model_structure`.
- Exact-shape profiling is now available with `91.15%` conv-forward coverage; top shapes include `80x80 256->64 1x1`, `82x82 128->128 3x3s2`, and `82x82 64->64 3x3s1 Winograd`.
- Exact-shape thread matrix shows the current `8`-thread default remains the best overall setting: `37.3557` ms bench mean; changing global threads is not a main optimization route.
- SGEMM phase profiling shows 1x1 pointwise BT packing is a real source-level opportunity: the top `80x80x32 256->64 1x1` shape spends `45.28%` of its branch time in BT packing/im2col.
- A standalone `pack8 + fp16sa + 1x1s1d1` BT-bypass prototype shows selective upside: `160x160 32->32` reaches `1.5738x` and `80x80 80->80` reaches `1.2624x`, while large-K shapes regress.
- The follow-up conditional NCNN routing gate was rejected: redirecting promoted shapes to NCNN's existing generic packed direct path regressed tensor E2E from `36.1421` ms to `37.2865` ms (`0.9693x`).
- A real shape-specific NCNN microkernel was then integrated for the promoted `pack8 + fp16sa + 1x1s1d1` classes. It preserved synthetic `out0` exactly (`mean_abs=0`, `max_abs=0`, `cosine=1.0`) but produced only `1.0017x` and `1.0049x` tensor E2E speedup in two gates.
- An aggressive variant added the marginal-positive `80x80 96->128` exact shape. It remained bit-exact on the synthetic tensor check and improved tensor E2E from `36.0558` ms to `35.5729` ms (`1.0136x`), still below the `1.02x` mainline gate.
- The same aggressive variant was also tested on the full video E2E path: total E2E improved from `48.5683` ms/frame to `48.1196` ms/frame (`1.0093x`), and inference-stage time improved from `37.7534` ms/frame to `37.3614` ms/frame (`1.0105x`).
- A dedicated hit profile now quantifies why the gain is small: the custom microkernel covers `1.5786` ms/inference, `4.43%` of candidate inference time. Hit shapes are `80x80 80->80` (`0.6858` ms/infer), `80x80 96->128` (`0.5013` ms/infer), and `160x160 32->32` (`0.3915` ms/infer).
- A new Winograd63 phase profile found a stronger source-level lead: decision=`probe_input_transform_pack_fusion_first`. Input-split profiling shows transpose-pack is often about half of input-stage work, e.g. `82x82 64->64` has input work split transform `45.98%` / pack `54.02%`; `82x82 32->16` has transform `49.61%` / pack `50.39%`; `162x162 16->8` has transform `56.45%` / pack `43.55%`.
- A Winograd63 fused input-pack prototype was implemented. It writes transformed values directly into the packed `BT_tile` layout and matches NCNN baseline exactly (`max_abs_error=0`) on all tested shapes, validating our layout analysis.
- Scalar fused-scatter is rejected (`0.2851x-0.6568x`). A stronger blocked-local-pack prototype uses `jj` blocks plus NEON transpose stores and promotes three exact shapes: `82x82x32` (`2.4535x`), `162x162x16` (`2.3181x`), and `22x22x64` (`1.4165x`). Two shapes remain rejected: `82x82x64` (`0.7775x`) and `42x42x64` (`0.6395x`).
- The blocked-local-pack candidate was integrated into an isolated NCNN source tree for promoted exact shapes. A first E2E run caught a real integration bug: `BT_tile` row stride must use `BT.w`, not `max_jj * max_kk`, because NCNN pads `TILE_N`. After the stride fix, tensor output was exact (`mean_abs=0`, `max_abs=0`, `cosine=1.0`) and tensor E2E improved `35.9505 -> 35.7217 ms` (`1.0064x`), below the `1.02x` mainline gate.
- A new `3x3/s2` direct-convolution microbench was added for the remaining P3 branch. It found two branch-positive exact shapes: first-layer `642x642 3->16 pack1to8` (`0.8505 -> 0.2699 ms`, `3.1516x`) and `322x322 16->32 pack8` (`0.7848 -> 0.6693 ms`, `1.1727x`). It also rejected `162x162 64->64`, `82x82 128->128`, and `42x42 128->128`, proving this route must be exact-shape gated.
- The exact-shape `3x3/s2` candidate was then integrated into an isolated NCNN source tree. It preserved synthetic output exactly (`mean_abs=0`, `max_abs=0`, `cosine=1.0`) but regressed tensor E2E from `36.0774` to `36.5559` ms (`0.9869x`).
- Split gates confirmed that neither sub-branch should be kept alone: `pack1to8-only` regressed to `0.9906x`, and `pack8-only` regressed to `0.9942x`, both output-exact. This closes the current direct-stride2 source branch as a negative ablation.
- Therefore this convolution source-code branch is a complete and defensible technical ablation, but not a final route. Generic compiler flags, OpenBLAS replacement, ACL whole-backend replacement, treating AOR as a convolution accelerator, scalar fused scatter, the current narrow Winograd blocked integration as default, and the current direct `3x3/s2` exact-shape patch are rejected or held. Further work needs broader Winograd/GEMM-side fusion, first-layer preprocess+conv fusion, or model-structure compute reduction to clear the E2E gate.

## Hot Conv Shapes

| Rank | Tag | Shape | Elempack | Calls | Total ms | Mean ms |
|---:|---|---|---:|---:|---:|---:|
| 1 | `Convolution_arm::forward` | 80x80x8 | 8 | 1800 | 753.8060 | 0.418781 |
| 2 | `Convolution_arm::forward` | 80x80x32 | 8 | 300 | 461.8490 | 1.539500 |
| 3 | `Convolution_arm::forward` | 40x40x16 | 8 | 1500 | 454.4140 | 0.302943 |
| 4 | `Convolution_arm::forward` | 80x80x16 | 8 | 300 | 433.8230 | 1.446080 |
| 5 | `Convolution_arm::forward` | 640x640x3 | 1 | 300 | 428.4890 | 1.428300 |
| 6 | `Convolution_arm::forward` | 320x320x2 | 8 | 300 | 425.4410 | 1.418140 |
| 7 | `Convolution_arm::forward` | 160x160x6 | 8 | 300 | 385.8920 | 1.286310 |
| 8 | `Convolution_arm::forward` | 160x160x8 | 8 | 300 | 356.7430 | 1.189140 |
| 9 | `Convolution_arm::forward` | 160x160x2 | 8 | 300 | 283.8000 | 0.945999 |
| 10 | `Convolution_arm::forward` | 40x40x24 | 8 | 1200 | 270.6570 | 0.225547 |
| 11 | `Convolution_arm::forward` | 80x80x10 | 8 | 600 | 250.6370 | 0.417728 |
| 12 | `Convolution_arm::forward` | 80x80x12 | 8 | 600 | 231.7840 | 0.386306 |

## Acceleration Library Fit For Conv

| Candidate | Can optimize conv? | Fit | Evidence | Next experiment |
|---|---|---|---|---|
| NCNN native convolution kernels | `yes_already_mainline` | highest | Native default is best in option matrix: 36.0515 ms; branch profile shows `fp16sa_sgemm` and `fp16sa_winograd63` are the true sub-hotspots. | Extend profiling to exact layer/kernel/out_channel, then attempt only shape-specific NCNN source probes. |
| Arm Compute Library / ACL | `possible_but_rejected_as_general_replacement` | low_now | ACL provides convolution algorithms, but our F16 top-shape bare microbench had zero representative wins versus NCNN branch mean. | Hold. Only revisit if exact-shape profiling finds a narrow layer where ACL's method is structurally better and layout bridge can be avoided. |
| OpenBLAS | `only_indirectly` | low | OpenBLAS accelerates BLAS/GEMM; YOLO convolution needs im2col/GEMM conversion unless a framework already does it. | Only test 1x1/GEMM-like hot shapes if branch timers show NCNN SGEMM is a bottleneck and im2col cost is amortized. |
| Arm Optimized Routines / AOR | `no_direct_conv` | none_for_conv | AOR targets common math/library routines; previous AOR tests helped DFL/softmax but not convolution kernels. | Keep AOR limited to activation/DFL math kernels; do not treat it as a convolution-kernel optimization route. |
| Global thread count tuning | `indirect_scheduling_only` | low | Exact-shape matrix shows 8 threads is still best overall; only first-layer `pack1to8` has a small 4-thread local win. | Keep 8 threads as default; only consider branch-local scheduling inside a source-level patch. |
| Arm NN | `possible_whole_backend` | low_medium | Arm NN uses ACL and supports model parsers, but is legacy/no longer actively maintained and would require backend migration. | Only consider after ACL microbench wins; otherwise do not split the mainline from NCNN. |
| Custom NEON convolution microkernel | `yes_but_narrow` | medium_for_specific_shapes | NCNN already uses ARM pack8/NEON paths; custom code must beat mature kernels on identified shape branches. | Only write a kernel for one branch after branch-level timers identify a repeated hot shape with a simple path. |
| 1x1 BT packing bypass/fusion | `correct_but_below_e2e_gate` | medium_ablation | SGEMM phase profile shows top 1x1 pointwise shapes spend 18%-45% of branch time in BT packing; standalone direct prototype wins on `32->32` and `80->80`; generic-direct routing regressed to `0.9693x`; true microkernel integration preserved output exactly and reached up to `1.0136x` tensor E2E / `1.0093x` video E2E; hit-profile coverage is `1.5786` ms/infer (`4.43%`). | Hold as an innovation ablation. Continue only if expanding to more shape classes or fusing more of SGEMM/packing can plausibly exceed 2% tensor E2E. |
| Winograd63 transform-to-BT fused pack | `e2e_positive_below_gate_hold` | medium_ablation | Blocked-local-pack is exact and branch-positive on three shapes; isolated NCNN integration is exact and `1.0064x` tensor E2E. | Hold as a deep source-code innovation ablation. Continue only if broader shape coverage or GEMM-side fusion can plausibly exceed `1.02x` tensor E2E. |
| 3x3 stride-2 direct microkernel | `reject_all_source_gates` | medium_negative_ablation | Branch microbench promotes `642x642 3->16 pack1to8` at `3.1516x` and `322x322 16->32 pack8` at `1.1727x`, but source gates regress: combined `0.9869x`, pack1to8-only `0.9906x`, pack8-only `0.9942x`; all output-exact. | Do not promote. Revisit only as first-layer preprocess+conv fusion or structure-level downsample reduction. |
| Model-structure conv reduction | `yes_by_avoiding_work` | high | Conv is >50% E2E; reducing high-resolution channel/blocks can save compute independent of backend ceiling. | Use direction-3 training branch to reduce high-resolution C2f/neck conv while preserving DFL-aware head. |

## Decision Tree

1. Completed: branch-level timers split Winograd / SGEMM / Direct / FP16 paths per hot shape.
2. Completed: ACL top-shape microbench rejected general ACL replacement.
3. Completed: exact-shape profiling records kernel/stride/dilation/in/out/activation for the inner conv branches.
4. Completed: exact-shape thread matrix rejected global thread tuning as a primary speedup.
5. Completed: SGEMM phase profile identified 1x1 BT packing as the first source-level patch candidate.
6. Completed: standalone 1x1 BT-bypass prototype microbench identified promoted and rejected shape classes.
7. Completed: conditional NCNN routing patch for promoted `pack8 + fp16sa + 1x1s1d1` shape classes.
8. Completed: tensor E2E gate rejected generic-direct routing (`36.1421` ms baseline vs `37.2865` ms candidate, `0.9693x`).
9. Completed: true shape-specific 1x1 direct microkernel integration; output consistency passed exactly, but tensor E2E speedup was only `1.0017x` and `1.0049x`.
10. Completed: aggressive shape-set variant added `80x80 96->128`; output consistency remained exact and tensor E2E reached `1.0136x`, still below the `1.02x` mainline gate.
11. Completed: video E2E supporting gate stayed positive but smaller: `48.5683 -> 48.1196` ms/frame, `1.0093x`.
12. Completed: microkernel hit profile quantified coverage at `1.5786` ms/infer, `4.43%` of candidate inference.
13. Completed: Winograd63 phase profiling found the next source-code target: input-transform/pack fusion.
14. Completed: Winograd63 input-split profiling narrowed the target to transform-to-BT fused pack, because transpose-pack is about half of input-stage work on several hot shapes.
15. Completed: Winograd63 fused-scatter prototype validated exact `BT_tile` layout (`max_abs_error=0`) but rejected scalar scatter as too slow (`0.2851x-0.6568x`).
16. Completed: Winograd63 blocked-local-pack microbench promoted three exact shapes with branch input-pack speedups from `1.4165x` to `2.4535x`, all exact.
17. Completed: isolated NCNN source integration for promoted Winograd shapes. Initial integration exposed a `BT.w` stride issue; after fixing it, output consistency passed exactly and tensor E2E reached `1.0064x`.
18. Completed: direct `3x3/s2` microbench for P3. It promotes only `642x642 3->16 pack1to8` and `322x322 16->32 pack8`; all higher-channel tested shapes are rejected.
19. Completed: isolated NCNN source patch for the two promoted direct `3x3/s2` shapes. Output consistency passed exactly, but tensor E2E regressed (`36.0774 -> 36.5559 ms`, `0.9869x`), so P3 is not promoted to video/COCO gates.
20. Completed: split direct `3x3/s2` gates. `pack1to8-only` reached `0.9906x`; `pack8-only` reached `0.9942x`; both are output-exact but performance-negative.
21. Do not promote the 1x1 microkernel, Winograd branch, or direct `3x3/s2` branch as final default yet. Keep them as source-level innovation ablations unless broader shape coverage or fusion clears tensor/video E2E gates.
22. Any future candidate must pass tensor consistency, COCO subset gate, and Phytium tensor/video E2E gate.

## Source Notes

- [NCNN](https://github.com/Tencent/ncnn): High-performance neural-network inference framework for mobile, embedded, and desktop CPU/Vulkan deployment.
- [Arm Compute Library](https://github.com/ARM-software/ComputeLibrary): Low-level ML functions optimized for Arm CPUs/GPUs; includes multiple convolution algorithms and FP32/FP16/INT8/BF16 data types.
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines): Architecture-aware implementations of common library functions for Arm processors; useful for math hot spots, not a convolution framework.
- [Arm NN](https://github.com/ARM-software/armnn): ML inference engine using Arm Compute Library, but the project is now described by Arm as legacy and no longer actively maintained.
- [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS): Optimized BLAS library; can accelerate GEMM, but convolution use requires im2col or a framework bridge.
- [Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308): Lavin and Gray's Winograd CNN work supports focusing on small-filter `3x3` convolution rather than generic direct convolution.
- [Optimizing Half Precision Winograd Convolution on ARM Many-core Processors](https://dl.acm.org/doi/10.1145/3546591.3547529): HAWC-style ARM FP16 Winograd work aligns with our focus on stage fusion, data layout, vectorization, and memory movement.

## Artifacts

- Operator priority: `results/json/operator_time_priority.json`
- Layout copy microbench: `docs/report/layout_copy_microbench.md`
- Conv option matrix: `docs/report/ncnn_conv_option_matrix.md`
- Conv branch profile: `docs/report/ncnn_conv_branch_profile.md`
- Conv exact-shape profile: `docs/report/ncnn_conv_exact_shape_profile.md`
- Conv exact-shape thread matrix: `docs/report/ncnn_conv_exact_thread_matrix.md`
- SGEMM phase profile: `docs/report/ncnn_sgemm_phase_profile.md`
- 1x1 BT-bypass prototype microbench: `docs/report/ncnn_1x1_bypass_microbench.md`
- 1x1 direct routing candidate gate: `docs/report/ncnn_1x1_direct_gate.md`
- 1x1 shape-specific microkernel gate: `docs/report/ncnn_1x1_microkernel_gate_r20.md`
- 1x1 aggressive shape-specific microkernel gate: `docs/report/ncnn_1x1_microkernel_gate_aggressive_r20.md`
- 1x1 aggressive shape-specific microkernel video gate compare: `docs/report/ncnn_1x1_microkernel_video_gate_compare.md`
- 1x1 microkernel hit profile: `docs/report/ncnn_1x1_microkernel_hit_profile.md`
- Winograd63 phase profile: `docs/report/ncnn_winograd_phase_profile.md`
- Winograd63 input-split profile: `docs/report/ncnn_winograd_inputsplit_profile.md`
- Winograd63 input fusion microbench: `docs/report/ncnn_winograd_input_fusion_microbench.md`
- Winograd63 blocked input-pack NCNN gate: `docs/report/ncnn_winograd_blocked_gate.md`
- Direct 3x3 stride-2 microbench: `docs/report/ncnn_direct3x3s2_microbench.md`
- Direct 3x3 stride-2 exact-shape NCNN gate: `docs/report/ncnn_direct3x3s2_gate.md`
- Direct 3x3 stride-2 split gate summary: `docs/report/ncnn_direct3x3s2_split_gate_summary.md`
- Convolution kernel route map: `docs/report/convolution_kernel_route_map.md`
- ACL FP16 conv microbench: `docs/report/acl_fp16_conv_microbench.md`
- Conv deep dive: `docs/report/convolution_kernel_deep_dive.md`
- Library-fit CSV: `results/raw_csv/convolution_kernel_library_fit.csv`
- Audit JSON: `results/json/convolution_kernel_optimization_audit.json`

