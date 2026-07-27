# Core Innovation Summary

Updated: 2026-06-11 21:30:00

## Current Technical Hypothesis

- The existing backend migration is not enough to claim a core innovation.
- The strongest validated technical route is Phytium-aware NCNN runtime/model co-design: packing/layout selection plus size-specific NCNN export.
- Operator-level innovation remains useful only if it passes both speed and COCO gates. Current exact SiLU, HardSwish, and FastSiLU-LUT results are negative or ablation evidence.

## Evidence Snapshot

- NCNN graph operators: Convolution=81, Swish=77, DepthWise=7, MatMul=2, Softmax=2.
- Estimated static GMACs: 1.667.
- Real NMS candidates: images=20, mean candidates/image=388.2.
- NEON NMS speedup: 0.555x, mismatch samples=0.
- Best NCNN runtime option: packing=True, threads=8, mean=36.379 ms/img.
- Best packing=false runtime: threads=8, mean=49.419 ms/img.
- Packing layout speedup: 1.358x.
- Real-tensor best NCNN runtime option: packing=True, threads=8, mean=36.560 ms/img.
- Real-tensor packing layout speedup: 1.352x.
- Video-tensor best NCNN runtime option: packing=True, threads=8, mean=36.468 ms/frame.
- Video-tensor packing layout speedup: 1.360x.
- Native full-video runner: 47.557 ms/frame, 21.03 FPS at 8 threads; speed gate vs Python wrapper not passed at 0.903x.
- 576 size-specific NCNN full COCO mAP50: 0.5318 vs 640 NCNN 0.5464.
- 576 size-specific native tensor E2E: 28.681 ms/frame, 1.288x faster than 640 native.
- HardSwish top12 speed gate passed at 1.0568x but failed subset-500 mAP by 0.0691 mAP50.
- FastSiLU-LUT512 activation-space p99 abs error: 0.00003432, but best NCNN fused native E2E speedup was only 1.00005x.
- Full NCNN INT8 was slower than FP32 native; protected INT8 microbench found four viable Conv shapes, but graph-level selective mixed INT8 was also slower.
- Protected mixed-INT8 fastest candidate: `conv9`, 38.471 ms/frame vs FP32 baseline 36.515 ms/frame, 0.949x.
- Attention residual-only ablation: 36.072 ms/frame vs FP32 baseline 36.513 ms/frame, 1.012x, candidate retention 0.9175.

## Decision

- Positive innovation 1: platform-aware NCNN packing/layout selection. It gives about 1.36x model-segment speedup without accuracy loss.
- Positive innovation 2: size-specific NCNN export. The 576 profile passes full COCO gates and gives 1.288x native tensor E2E speedup.
- Negative operator results are retained as evidence: exact fused SiLU is correct but not faster; HardSwish is faster but inaccurate; FastSiLU-LUT is accurate in activation space but not faster in the current kernel form.
- P40 closes the current mixed-INT8 path: selective NCNN INT8 does not pass the speed gate, so it is rejected before COCO mAP.
- P41 closes the no-training attention/C2PSA ablation path: measured speed lower bound is below 3%, so it is rejected before COCO mAP.
- Final evidence consolidation is complete in `docs/report/final_evidence_package.md`. The native full-video runner is complete but is not promoted because ffmpeg I/O plus hand-written preprocessing make the full path slower than the current Python wrapper evidence. Do not continue INT8 or attention ablation unless a new implementation changes the measured speed lower bound.

## Evidence Files

- Layer/operator profile: `results/json/ncnn_param_profile_yolo11n.json`
- Real NMS candidates: `results/json/real_nms_candidates.json`
- NMS benchmark: `results/json/nms_real_bench.json`
- NCNN runtime options: `results/json/ncnn_runtime_options_yolo11n.json`
- NCNN real-tensor runtime options: `results/json/ncnn_runtime_options_yolo11n_real_tensors.json`
- NCNN video-tensor runtime options: `results/json/ncnn_runtime_options_yolo11n_video_tensors.json`
- Native full-video E2E: `results/json/native_video_e2e_yolo11n_100f.json`, `docs/report/native_video_e2e.md`
- Size-specific route: `results/json/size_specific_ncnn_export_summary.json`, `docs/report/size_specific_ncnn_export.md`
- FastSiLU-LUT gate: `results/json/fastsilu_lut_summary.json`, `docs/report/fastsilu_lut_operator.md`
- Mixed-precision viability: `results/json/ncnn_conv_int8_viability.json`, `docs/report/ncnn_int8_viability.md`
- Protected mixed precision: `results/json/ncnn_mixed_int8_summary.json`, `docs/report/ncnn_mixed_precision_search.md`
- Attention ablation: `results/json/attention_ablation_summary.json`, `docs/report/attention_ablation_exploration.md`
- Final evidence package: `results/json/final_evidence_package.json`, `docs/report/final_evidence_package.md`
- Final defense materials: `docs/report/final_competition_brief.md`, `docs/report/final_defense_qna.md`, `docs/report/final_ppt_outline.md`, `results/raw_csv/final_defense_key_claims.csv`
- Final editable PPTX: `docs/presentation/phytium-vision-turbo-final-defense.pptx`, `docs/presentation/final-defense-contact-sheet.png`, `docs/report/final_pptx_build_report.md`
- Human-readable reports: `docs/report/ncnn_layer_profile.md`, `docs/report/neon_postprocess_benchmark.md`

