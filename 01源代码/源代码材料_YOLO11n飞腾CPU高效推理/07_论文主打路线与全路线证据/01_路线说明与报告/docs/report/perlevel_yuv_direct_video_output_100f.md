# Per-Level Tail + YUV420p Direct Video Gate

Updated: 2026-06-17 13:07:50

## Decision

- Decision: `promote_combo_candidate`
- Scope: `output-video`; draw enabled: `True`
- Gate: candidate speedup >= `1.020x`; measured `1.0594x`

## Results

| Route | Reader | Preprocess | Read | Pre | Infer | Decode | NMS | Draw | Encode | Total | P95 | FPS | Speedup | Kept |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_perlevel` | `pipe` | `current_scalar` | 2.896 | 3.550 | 27.223 | 0.570 | 0.002 | 0.021 | 2.427 | 36.688 | 41.221 | 27.26 | 1.0000x | 2.27 |
| `candidate_perlevel_yuv_direct` | `ffmpeg_linked_yuv420p` | `yuv420p_direct_nearest_uv_omp` | 3.178 | 1.289 | 27.206 | 0.552 | 0.002 | 0.021 | 2.385 | 34.632 | 39.977 | 28.87 | 1.0594x | 2.28 |

## Interpretation

- This gate tests whether the video input-chain optimization stacks with the per-level tail decoder.
- It does not change COCO accuracy evidence; YUV direct has its own COCO smoke gate and is treated as an E2E video-path optimization.
- When output videos are requested, the YUV direct path materializes a BGR frame from the same decoded AVFrame for drawing and ffmpeg encode.

## Artifacts

- Baseline JSON: `results/json/perlevel_yuv_direct_video_output_100f_baseline.json`
- Candidate JSON: `results/json/perlevel_yuv_direct_video_output_100f_candidate.json`
- Summary JSON: `results/json/perlevel_yuv_direct_video_output_100f.json`
- CSV: `results/raw_csv/perlevel_yuv_direct_video_output_100f.csv`
- baseline_perlevel output video: `videos/output/perlevel_yuv_direct_video_output_100f_baseline.mp4`
- candidate_perlevel_yuv_direct output video: `videos/output/perlevel_yuv_direct_video_output_100f_candidate.mp4`

