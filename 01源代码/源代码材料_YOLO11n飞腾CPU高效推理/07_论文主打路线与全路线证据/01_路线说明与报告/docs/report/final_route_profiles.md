# Final Route Profiles

Updated: 2026-06-18 11:32:55

## Decision

- Delivery mode: `dual_profile_delivery`.
- Keep the 640 profile as the conservative full-accuracy route.
- Use the 576 size-specific profile as the speed-priority route because it passes full COCO loss gates and native E2E speed gate.

## Profiles

| Profile | Route | Role | Full COCO mAP50 | Full COCO mAP50-95 | Native ms/frame | Native FPS | Threads |
|---|---|---|---:|---:|---:|---:|---:|
| accuracy_profile | YOLO11n + NCNN FP32 + 640 | maximum-accuracy default | 0.5464 | 0.3903 | 36.948 | 27.07 | 8 |
| speed_profile | YOLO11n + NCNN FP32 + 576 size-specific export | speed-priority candidate | 0.5318 | 0.3780 | 28.681 | 34.87 | 8 |

## Profile Delta

- 576 speed profile mAP50 loss vs 640: `0.014607`.
- 576 speed profile mAP50-95 loss vs 640: `0.012270`.
- 576 native tensor E2E speedup vs 640: `1.288x`.
- Full COCO gate pass: `True`.
- Speed gate pass: `True`.

## Source-Level Candidate

- Candidate: `winograd_input_output_n88`.
- Route: `YOLO11n + NCNN FP32 + 640 + Winograd-N88 source patch`.
- Decision: `mainline_source_candidate_relaxed_gate`.
- Tensor E2E speedup: `1.0163x`.
- Native video total speedup: `1.0155x`; inference-stage speedup: `1.0188x`.
- Gate policy: strict `1.020x`, relaxed `1.015x`; exact output: `True`.
- Evidence: `docs/report/winograd_n88_delivery_candidate.md`.

## Video-Chain Combo Candidate

- Candidate: `perlevel_yuv_direct_video_chain`.
- Route: `Per-level RegMax tail + FFmpeg YUV420p direct NEON/OMP preprocessing`.
- Decision: `promote_combo_candidate`.
- Scope: `100-frame no-draw/no-output native video gate`; this is an input-chain throughput result, not an additional mAP claim.
- Baseline: `pipe` + `current_scalar` = `32.465` ms/frame, `30.80` FPS.
- Candidate: `ffmpeg_linked_yuv420p` + `yuv420p_direct_nearest_uv_omp` = `27.269` ms/frame, `36.67` FPS.
- Native video-chain speedup: `1.1906x`.
- Evidence: `docs/report/perlevel_yuv_direct_video_gate_100f.md`.

## Formal Output-Video Gate

- Candidate: `perlevel_yuv_direct_video_chain`.
- Route: `Per-level RegMax tail + FFmpeg YUV420p direct NEON/OMP preprocessing`.
- Decision: `promote_combo_candidate`.
- Scope: `output-video`; draw enabled: `True`.
- Baseline: `pipe` + `current_scalar` = `36.688` ms/frame, `27.26` FPS.
- Candidate: `ffmpeg_linked_yuv420p` + `yuv420p_direct_nearest_uv_omp` = `34.632` ms/frame, `28.87` FPS.
- Output-video speedup: `1.0594x`.
- Baseline output: `videos/output/perlevel_yuv_direct_video_output_100f_baseline.mp4`.
- Candidate output: `videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4`.
- Evidence: `docs/report/perlevel_yuv_direct_video_output_100f.md`.

## Reproduction Commands

Generate this final profile report:

```bash
PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/49_make_final_delivery.sh
```

Re-run the 576 size-specific exploration:

```bash
PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/48_run_size_specific_ncnn.sh --sizes 576,512 --tensor-limit 100 --runs 3 --warmup 2
```

Re-run native tensor E2E for the 640 route:

```bash
PYTHON_BIN=/path/to/yolo11n_env/bin/python bash scripts/41_benchmark_native_tensor_e2e.sh --threads-list 8 --packing-list 1 --runs 3 --warmup 2
```

## Evidence

- accuracy_profile full COCO: `results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json`
- accuracy_profile native E2E: `results/json/native_ncnn_tensor_e2e_yolo11n_100f_after_silu_patch.json`
- speed_profile full COCO: `results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json`
- speed_profile native E2E: `results/json/size_specific_yolo11n_ncnn_img576_native_e2e_100f.json`
- comparison_md: `docs/report/core_innovation_comparison.md`
- winograd_n88_md: `docs/report/winograd_n88_delivery_candidate.md`
- perlevel_yuv_md: `docs/report/perlevel_yuv_direct_video_gate_100f.md`
- perlevel_yuv_output_md: `docs/report/perlevel_yuv_direct_video_output_100f.md`
- size_specific_md: `docs/report/size_specific_ncnn_export.md`
- narrative_md: `docs/report/deep_tech_final_narrative.md`
