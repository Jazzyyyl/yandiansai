# Final Evidence Package

Updated: 2026-06-17 13:11:39

## Final Decision

- Conservative accuracy route: `YOLO11n + NCNN FP32 + 640`.
- Speed-priority route: `YOLO11n + NCNN FP32 + 576 size-specific export`.
- Primary technical innovation: Phytium-aware NCNN packing/layout selection, validated on synthetic, real-image, and video-frame tensors.
- Secondary deliverable innovation: size-specific NCNN export at 576, which trades a bounded full-COCO mAP loss for a measured native E2E speedup.
- Source-level innovation candidate: NCNN Winograd-N88 hot-branch schedule and memory-path tuning, promoted under the relaxed industrial gate with exact output equality.
- Video-chain combo candidate: per-level RegMax fast tail plus YUV420p direct preprocessing, measured at no-draw native video E2E speedup without changing model semantics.
- Formal demo-chain evidence: the same YUV direct path now supports draw+encode output video and still passes the 1.02x gate.
- Rejected or not-promoted attempts are retained as evidence: HardSwish approximation, FastSiLU LUT, full INT8, protected mixed INT8, no-training attention ablation, and the native full-video loop.

## Final Routes

| Profile | Route | mAP50 | mAP50-95 | Native ms/frame | Native FPS | Speedup vs 640 | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| accuracy_profile | YOLO11n + NCNN FP32 + 640 | 0.546427 | 0.390315 | 36.9476 | 27.0654 | 1.0000 | `results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json` |
| speed_profile | YOLO11n + NCNN FP32 + 576 size-specific export | 0.531820 | 0.378045 | 28.6809 | 34.8664 | 1.2882 | `results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json` |

## Promoted And Supporting Innovations

| ID | Name | Metric | Baseline ms | Optimized ms | Speedup | mAP50 loss | Decision | Evidence |
|---|---|---|---:|---:|---:|---:|---|---|
| A | Phytium-aware NCNN packing/layout | video tensor model segment | 49.5885 | 36.4679 | 1.3598 | 0.000000 | `promote_primary` | `results/json/ncnn_runtime_options_yolo11n_video_tensors.json` |
| A-real | Packing/layout real-image confirmation | real COCO tensor model segment | 49.4114 | 36.5598 | 1.3515 | 0.000000 | `support_primary` | `results/json/ncnn_runtime_options_yolo11n_real_tensors.json` |
| A2 | Native tensor E2E harness | 100 video tensors x 3 runs | 42.9375 | 36.9476 | 1.1621 | 0.000000 | `promote_measurement_harness` | `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json` |
| G | Size-specific NCNN 576 export | full COCO + native tensor E2E |  |  | 1.2882 | 0.014607 | `promote_speed_profile` | `results/json/final_route_profiles.json` |
| H | NCNN Winograd-N88 source-level hot branch | tensor replay + native video transfer | 36.2638 | 35.6807 | 1.0163 | 0.000000 | `mainline_source_candidate_relaxed_gate` | `results/json/winograd_n88_delivery_candidate.json` |
| I | Per-level tail + YUV420p direct video chain | 100-frame no-draw native video E2E | 32.4651 | 27.2687 | 1.1906 | 0.000000 | `promote_combo_candidate` | `results/json/perlevel_yuv_direct_video_gate_100f.json` |
| I-output | Per-level tail + YUV420p direct output-video path | 100-frame draw+encode native video E2E | 36.6881 | 34.6322 | 1.0594 | 0.000000 | `promote_combo_candidate` | `results/json/perlevel_yuv_direct_video_output_100f.json` |

## Rejected / Not-Promoted Candidates

| ID | Candidate | Variant | Speedup | Accuracy/smoke signal | Failure reason | Decision | Evidence |
|---|---|---|---:|---|---|---|---|
| B2 | HardSwish Conv-SiLU approximation | all | 1.0928 | subset-500 mAP50 loss 0.082721 | speed exists but accuracy loss is far above gate | `reject_after_accuracy_gate` | `results/json/hardswish_approx_summary.json` |
| B3 | FastSiLU-LUT512 fused activation | all | 1.0001 | activation p99 abs 0.00003432 | low activation error but no runtime speedup | `reject_before_accuracy_gate` | `results/json/fastsilu_lut_summary.json` |
| F | Full NCNN INT8 | calib500 | 0.8750 | mean candidates 0.91 vs fp32 9.21 | slower than FP32 and suppresses detections | `reject_before_full_coco` | `results/json/ncnn_int8_calib500_native_e2e_100f.json` |
| F3 | Protected mixed-INT8 islands | conv9 | 0.9492 | candidate retention 1.0727 | quant/dequant overhead dominates graph-level performance | `reject_mixed_int8_before_accuracy` | `results/json/ncnn_mixed_int8_summary.json` |
| C | Attention/C2PSA no-training ablation | residual_only | 1.0122 | residual candidate retention 0.9175; local candidate retention 0.0000 | speed lower bound is below 3 percent and local-only collapses candidates | `reject_attention_ablation_before_accuracy` | `results/json/attention_ablation_summary.json` |
| A3 | Native full-video C++ runner | threads=8, packing=True | 0.9029 | 100-frame demo output, p95 51.968 ms, frames 100 | complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing | `keep_demo_harness_not_promote` | `results/json/native_video_e2e_yolo11n_100f.json` |

## Generated Artifacts

- JSON: `results/json/final_evidence_package.json`
- Route CSV: `results/raw_csv/final_route_comparison.csv`
- Innovation CSV: `results/raw_csv/final_innovation_matrix.csv`
- Rejected-candidate CSV: `results/raw_csv/final_rejected_candidates.csv`
- Figure: `results/figures/final_evidence/final_route_latency.png`
- Figure: `results/figures/final_evidence/innovation_speedup.png`
- Figure: `results/figures/final_evidence/rejected_candidate_speedup.png`

## Reproduction

```bash
PYTHON_BIN=~/project_venv/.venv/bin/python bash scripts/60_make_final_evidence_package.sh
```

This package is a consolidation step. It reads previously measured JSON files and does not run new benchmarks.

