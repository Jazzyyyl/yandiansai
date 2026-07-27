# Core Innovation Comparison

Updated: 2026-06-17 13:11:38

## Unified Matrix

| Route | Status | Mechanism | mAP50 | mAP50-95 | Video FPS | Speedup/Retention | Decision |
|---|---|---|---:|---:|---:|---|---|
| Baseline-ORT | measured | ONNX Runtime CPU baseline | 0.5471 | 0.3906 | 14.61 | - | reference baseline |
| Baseline-NCNN | measured | Ultralytics NCNN FP32 baseline | 0.5464 | 0.3903 | 23.07 | - | current fastest delivered route |
| A-packing-layout | measured | Phytium-aware NCNN packing/layout selection | 0.5464 | 0.3903 | 0.00 | model 1.360x | keep as primary innovation |
| B-conv-swish | screened | Conv+Swish repeated-chain fusion or approximation | 0.0000 | 0.0000 | 0.00 | - | no lossless param fusion; needs custom kernel or gated HardSwish approximation |
| C-attention-ablation | screened | Attention/C2PSA bypass or lightweight replacement | 0.0000 | 0.0000 | 0.00 | - | high novelty, high accuracy risk; subset-500 gate required |
| D-candidate-pruning | measured | Detection-head candidate budget before NMS | 0.0000 | 0.0000 | 0.00 | post 1.071x; ret 0.9851 | ablation until COCO gate passes |
| E-input-size | measured | Input-size ladder and dynamic resolution policy | 0.0003 | 0.0001 | 0.67 | - | reject for current NCNN export |
| H-winograd-n88 | measured | NCNN source-level Winograd hot-branch schedule and memory-path tuning | 0.5464 | 0.3903 | 20.94 | model 1.016x; ret 1.0000 | promote under relaxed industrial gate |
| I-perlevel-yuv-direct | measured | Stack per-level RegMax tail decoder with FFmpeg-linked YUV420p direct NEON/OMP preprocessing | 0.5464 | 0.3903 | 36.67 | video-chain 1.191x; ret 1.0000 | promote video-chain combo candidate |
| I-output-video | measured | Formal draw+encode demo path using YUV direct tensor input plus on-demand BGR frame materialization | 0.5464 | 0.3903 | 28.87 | video-chain 1.059x; ret 1.0000 | promote formal output-video path |

## Readout

- A is the current validated core innovation and should remain in the final route.
- B is the next operator-level target because Conv+Swish appears repeatedly in the dominant compute path.
- C is the next structure-level target, but it is high risk and must pass subset-500 before any full evaluation.
- D is measured as a negative result for the current gate: pruning speeds up NMS only when it loses too many kept detections.
- E is rejected for the current NCNN export: non-640 input sizes are unstable or destroy accuracy.
- H is the current source-level NCNN Winograd candidate. It passes the relaxed industrial gate with exact output equality and transfers from tensor replay to native video E2E.
- I is the strongest current video-chain combo: per-level tail decode plus YUV420p direct preprocessing reaches a measured no-draw native video speedup and should be mainlined next.
- I-output verifies that the same YUV direct path can produce draw+encode demo videos while still passing the 1.02x industrial gate.
