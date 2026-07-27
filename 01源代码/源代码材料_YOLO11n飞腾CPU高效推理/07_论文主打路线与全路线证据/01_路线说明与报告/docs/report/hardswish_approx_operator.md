# HardSwish Approximation Operator Exploration

Updated: 2026-06-11 16:55:27

## Scope

- Experiment: rewrite safe `Convolution -> Swish` chains into fused NCNN `Convolution` with `activation_type=6` HardSwish.
- This is an approximation, not a lossless transform. Accuracy validation is allowed only if speed sanity passes.
- Speed gate: native tensor E2E speedup >= `1.050x`.
- Accuracy gate: mAP50 loss <= `0.010`, mAP50-95 loss <= `0.015`.

## Baseline

- Baseline JSON: `results/json/hardswish_approx_baseline_native_e2e_100f.json`
- Baseline total: `36.433` ms/frame
- Baseline inference: `35.500` ms/frame

## Results

| Variant | Fused Pairs | Total ms | Inference ms | FPS | Candidates | Kept | Speedup | Inference Speedup | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| all | 71 | 33.338 | 32.345 | 30.00 | 8.98 | 1.91 | 1.0928x | 1.0976x | pass |
| top12 | 12 | 34.474 | 33.451 | 29.01 | 9.12 | 1.93 | 1.0568x | 1.0612x | pass |
| top4 | 4 | 35.868 | 34.941 | 27.88 | 9.43 | 1.99 | 1.0157x | 1.0160x | fail |

## Subset Accuracy Gate

| Route | mAP50 | mAP50-95 | Loss mAP50 | Loss mAP50-95 | Speed Gate | Accuracy Gate |
|---|---:|---:|---:|---:|---|---|
| Baseline | 0.5718 | 0.4217 | 0.0000 | 0.0000 | - | - |
| HardSwish all | 0.4891 | 0.3412 | 0.0827 | 0.0805 | pass | fail |
| HardSwish top12 | 0.5027 | 0.3640 | 0.0691 | 0.0577 | pass | fail |

## Decision

- Decision: reject HardSwish approximation after subset accuracy validation. Speed improves, but mAP loss is too large.
- If a future lower-level approximation kernel changes speed, rerun this same gate before any mAP claim.

## Evidence

- Summary JSON: `results/json/hardswish_approx_summary.json`
- all rewrite: `results/json/rewrite_ncnn_conv_hardswish_all.json`
- all E2E: `results/json/hardswish_all_native_e2e_100f.json`
- top12 rewrite: `results/json/rewrite_ncnn_conv_hardswish_top12.json`
- top12 E2E: `results/json/hardswish_top12_native_e2e_100f.json`
- top4 rewrite: `results/json/rewrite_ncnn_conv_hardswish_top4.json`
- top4 E2E: `results/json/hardswish_top4_native_e2e_100f.json`
- Baseline accuracy JSON: `results/json/val_coco_val2017_500_yolo11n_ncnn_fp32.json`

