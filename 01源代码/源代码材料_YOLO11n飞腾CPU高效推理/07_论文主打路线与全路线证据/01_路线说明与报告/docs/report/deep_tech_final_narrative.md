# Deep Technical Innovation Narrative

Updated: 2026-06-11

## Executive Readout

The project now has two validated positive technical routes and several documented negative results.

Final conservative route:

- `YOLO11n + NCNN FP32 + 640 input`
- Full COCO mAP50: `0.5464`
- Full COCO mAP50-95: `0.3903`
- 100-frame wrapper video: `23.07 FPS`
- Native tensor E2E: `26.80 FPS`

Final speed candidate:

- `YOLO11n + NCNN FP32 + 576 size-specific export`
- Full COCO mAP50: `0.5318`
- Full COCO mAP50-95: `0.3780`
- Full COCO mAP50 loss vs 640 NCNN: `0.0146`
- Native tensor E2E: `34.87 FPS`
- Native tensor speedup vs 640 native: `1.288x`

The recommended final narrative is:

1. Use 640 NCNN FP32 as the maximum-accuracy default route.
2. Present 576 size-specific NCNN as the speed-priority route because it passes full COCO loss gates and gives a large native E2E speedup.
3. Present packing/layout and native tensor E2E as the platform-aware measurement and runtime optimization foundation.

## Core Innovation 1: Phytium-Aware NCNN Packing/Layout

Evidence:

- packing=false, 8 threads, video tensors: `49.589 ms/frame`
- packing=true, 8 threads, video tensors: `36.468 ms/frame`
- model-segment speedup: `1.360x`
- ORT/NCNN detection consistency was previously verified.

Technical point:

- This is a platform-aware runtime layout decision, not a model change.
- It exploits the NCNN packing path that fits the Phytium aarch64 CPU better than the unpacked path.

Why it matters:

- It gives a large speedup without mAP loss.
- It becomes the baseline for all deeper experiments.

## Core Innovation 2: Native NCNN Tensor E2E Harness

Evidence:

- wrapper baseline: `42.938 ms/frame`, `23.29 FPS`
- native tensor E2E: `37.312 ms/frame`, `26.80 FPS`
- speedup: `1.151x`

Technical point:

- The native C++ runner measures NCNN inference, YOLO decode, and NMS without the Ultralytics/Python wrapper.
- It exposes whether low-level changes actually improve end-to-end inference work.

Why it matters:

- It turns later operator and size experiments into reproducible, comparable measurements.
- It found that decode+NMS costs about `1 ms/frame`, while model inference remains the main bottleneck.

## Core Innovation 3: Size-Specific NCNN Export Policy

The earlier failed input-size ladder reused a fixed 640 NCNN export at 576/512, which caused accuracy collapse or runtime errors. The new experiment re-exported NCNN models specifically at each input size.

Evidence:

| Route | Full COCO mAP50 | Full COCO mAP50-95 | Native E2E | Speedup | Decision |
|---|---:|---:|---:|---:|---|
| 640 NCNN | 0.5464 | 0.3903 | 36.948 ms | 1.000x | max-accuracy default |
| 576 size-specific NCNN | 0.5318 | 0.3780 | 28.681 ms | 1.288x | speed candidate |
| 512 size-specific NCNN | subset-500 mAP50 0.5516 | subset-500 mAP50-95 0.4086 | 21.619 ms | 1.709x | ablation, mAP50 loss too high |

Technical point:

- Size reduction is only valid when the model is exported for that input shape.
- 576 hits a useful accuracy/speed Pareto point.
- 512 is faster but violates the mAP50 loss gate.

Why it matters:

- This becomes a real model/runtime co-design innovation: the input shape is not blindly reduced; it is exported, measured, gated, and compared on full COCO.

## Negative Result 1: Exact Conv+SiLU Fusion

Implementation:

- Added `activation_type=7` exact SiLU to NCNN fused activation.
- Rewrote safe `Conv -> Swish` chains into fused Conv variants.
- Variants: top4, top12, all safe pairs.

Correctness:

- synthetic raw output cosine: `1.0`
- max absolute error: `0.0`

Speed:

- same-environment baseline: `36.9476 ms/frame`
- fused top4: `37.0703 ms/frame`
- fused top12: `37.1885 ms/frame`
- fused all: `37.2206 ms/frame`

Decision:

- Correct but not faster.
- Do not promote this implementation.

Interpretation:

- NCNN's standalone ARM Swish path is already efficient enough that this first fused epilogue does not save time.

## Negative Result 1b: HardSwish Approximation

Implementation:

- Rewrote safe `Conv -> Swish` chains into fused NCNN `Convolution` with `activation_type=6` HardSwish.
- Generated top4, top12, and all-safe variants.
- Validated speed first, then COCO subset-500 accuracy for speed-passing variants.

Speed:

- baseline native tensor E2E: `36.433 ms/frame`
- top12: `34.474 ms/frame`, `1.0568x`
- all-safe: `33.338 ms/frame`, `1.0928x`

Accuracy:

- baseline subset-500: mAP50 `0.5718`, mAP50-95 `0.4217`
- top12: mAP50 `0.5027`, mAP50-95 `0.3640`
- all-safe: mAP50 `0.4891`, mAP50-95 `0.3412`

Decision:

- Reject after accuracy gate.
- This is a useful operator negative result: the approximation is faster, but the accuracy loss is too large for the contest route.

## Negative Result 1c: Distribution-Aware FastSiLU LUT

Motivation:

- HardSwish was fast but too inaccurate, so the next operator path used captured SiLU input distributions instead of a generic activation replacement.
- The search evaluated 3.85M activation samples from 77 Conv-BN outputs that feed SiLU.

Activation-space result:

- Best candidate: `lut_512_lo-4_hi8`
- mean absolute error: `0.00002265`
- p99 absolute error: `0.00003432`
- max absolute error: `0.00268269`
- HardSwish reference p99 absolute error: `0.10573280`

NCNN implementation:

- Added custom fused `activation_type=8` FastSiLU-LUT512 to NCNN.
- Rewrote safe `Conv -> Swish` chains into fused Convolution variants.
- Variants: top4, top12, all 71 safe pairs.

Speed:

- baseline native tensor E2E: `36.6105 ms/frame`
- all-safe LUT: `36.6086 ms/frame`, `1.00005x`
- top12 LUT: `36.7943 ms/frame`, `0.9950x`
- top4 LUT: `37.0068 ms/frame`, `0.9893x`

Decision:

- Reject before COCO mAP because the speed gate is not met.
- Low approximation error alone is not sufficient for a platform innovation.

Interpretation:

- The current LUT implementation uses lane-wise scalar lookup inside the ARM vector path, so it does not create real SIMD throughput.
- Future activation work should only continue if it uses a vectorized PWL/polynomial epilogue or a deeper NCNN ARM kernel rewrite.

## Negative Result 2: Full NCNN INT8

Implementation:

- Built `ncnn2table` and `ncnn2int8`.
- Calibrated with COCO subset-500 using KL.

Result:

- FP32 native: `36.9476 ms/frame`
- INT8 calib500: `42.2248 ms/frame`
- speedup vs FP32: `0.875x`
- mean candidates: `0.91`

Decision:

- Reject full INT8.
- Mixed precision remains possible only if head/stem/attention protection can restore output quality and still beat FP32.

## Open Result 2b: Mixed-Precision INT8 Viability Gate

Implementation:

- Repaired the Conv FP32-vs-INT8 microbench so each shape/pack runs in an isolated child process.
- Corrected INT8 Convolution weight construction to use int8 weight Mat data.
- Removed NaN checksum from JSON output so failed cases and measured cases are separated cleanly.

Low-level result:

| Shape | Pack | FP32 ms | INT8 float-input ms | Speedup | Decision |
|---|---:|---:|---:|---:|---|
| conv_9 | 4 | 2.2825 | 1.2938 | 1.7641x | viable |
| conv_4 | 4 | 2.2467 | 1.7043 | 1.3183x | viable |
| conv_8 | 4 | 3.6585 | 0.8871 | 4.1239x | viable |
| conv_13 | 4 | 1.2696 | 0.4881 | 2.6011x | viable |

Caveat:

- conv_14 and conv_24 fail in isolated layer API for both pack1/pack4.
- This is not yet a model-level speed or accuracy result.

Decision:

- This gate justified one graph-level protected mixed-precision experiment.
- It did not justify a route claim by itself.

## Negative Result 2c: Protected Mixed-Precision INT8

Implementation:

- Reused the COCO subset-500 calibration table.
- Filtered the NCNN calibration table so `ncnn2int8` only quantizes P37 viable Conv islands.
- Kept stem, detection head, attention/C2PSA, depthwise layers, and isolated-crashing Conv shapes in FP32.
- Tested four candidates: `conv9`, `conv8_conv13`, `conv9_conv4`, and `viable4`.

Speed:

| Variant | Quantized Layers | Native Tensor E2E | Speedup vs FP32 |
|---|---|---:|---:|
| FP32 baseline | none | 36.515 ms/frame | 1.000x |
| conv9 | conv_9 | 38.471 ms/frame | 0.949x |
| conv8_conv13 | conv_8, conv_13 | 39.958 ms/frame | 0.914x |
| conv9_conv4 | conv_9, conv_4 | 40.897 ms/frame | 0.893x |
| viable4 | conv_9, conv_4, conv_8, conv_13 | 42.078 ms/frame | 0.868x |

Decision:

- Reject before COCO mAP.
- The speed gate fails for every protected mixed-INT8 candidate.

Interpretation:

- Per-layer INT8 speedups from isolated microbenchmarks do not transfer to the full NCNN graph in this configuration.
- The likely cost is repeated quant/dequant boundaries and less favorable scheduling around isolated INT8 islands.
- Future INT8 work should only continue if it can fuse larger int8 regions or modify the NCNN execution path to avoid island-boundary overhead.

## Negative Result 3: Candidate Pruning and Fixed-Export Input Ladder

Candidate pruning:

- topk_1000 retains `0.9851` of baseline keeps but only gives `1.071x` NMS speedup.
- Since NMS is about `1 ms/frame` in native E2E, this cannot be a main route.

Fixed-export input ladder:

- Reusing the 640 NCNN export at 576/512 was invalid.
- 576 collapsed mAP and 512 failed earlier.
- The corrected experiment is the size-specific export route above.

## Negative Result 4: No-Training Attention/C2PSA Ablation

Implementation:

- Located the attention-like block around `matmul_175`, `softmax_1`, `matmultransb_0`, `convdw_180`, and `conv_38`.
- Added a native runner `--output out0` option so graph rewrites with dead branches still extract the final YOLO output.
- Tested two NCNN graph rewrites without retraining:
  - `local_only`: removes the MatMul/Softmax attention contribution and keeps the depthwise local mixer path.
  - `residual_only`: bypasses the whole attention branch and forwards the residual input.

Speed and smoke result:

| Variant | Native Tensor E2E | Speedup vs FP32 | Candidate Retention | Decision |
|---|---:|---:|---:|---|
| FP32 baseline | 36.513 ms/frame | 1.000x | 1.0000 | reference |
| local_only | 36.032 ms/frame | 1.013x | 0.0000 | reject |
| residual_only | 36.072 ms/frame | 1.012x | 0.9175 | reject |

Decision:

- Reject before COCO mAP.
- The speed lower bound is below the 3% gate.
- `local_only` collapses candidates, and `residual_only` is too small a speed gain to justify accuracy-risk escalation.

Interpretation:

- The C2PSA/attention block has higher novelty than runtime tuning, but it is not a dominant latency source in YOLO11n NCNN on this CPU.
- Any future attention replacement would need retraining/distillation for accuracy recovery, but the measured speed upside is too small to prioritize.

## Final Recommendation

Use two final profiles:

| Profile | Route | Use Case | Why |
|---|---|---|---|
| Accuracy profile | YOLO11n NCNN FP32 640 | final accuracy table and conservative default | best full COCO mAP among optimized NCNN routes |
| Speed profile | YOLO11n NCNN FP32 576 size-specific | speed-focused demo and innovation highlight | full COCO loss within gate, native E2E `1.288x` faster |

The strongest technical contribution is the combination:

- Phytium-aware NCNN packing/layout,
- native NCNN tensor E2E measurement,
- size-specific NCNN export with full COCO gating.

This combination is measurable, reproducible, and tied directly to the Phytium CPU platform.

