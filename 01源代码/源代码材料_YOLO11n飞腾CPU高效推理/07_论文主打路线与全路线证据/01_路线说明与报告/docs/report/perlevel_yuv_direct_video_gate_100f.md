# Per-Level Tail + YUV420p Direct Video Gate

Updated: 2026-06-17 12:49:58

## Decision

- Decision: `promote_combo_candidate`
- Gate: candidate speedup >= `1.020x`; measured `1.1906x`

## Results

| Route | Reader | Preprocess | Read | Pre | Infer | Decode | NMS | Draw | Encode | Total | P95 | FPS | Speedup | Kept |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_perlevel` | `pipe` | `current_scalar` | 2.589 | 3.178 | 26.145 | 0.550 | 0.002 | 0.000 | 0.000 | 32.465 | 35.400 | 30.80 | 1.0000x | 2.27 |
| `candidate_perlevel_yuv_direct` | `ffmpeg_linked_yuv420p` | `yuv420p_direct_nearest_uv_omp` | 1.126 | 0.507 | 25.069 | 0.565 | 0.002 | 0.000 | 0.000 | 27.269 | 30.935 | 36.67 | 1.1906x | 2.28 |

## Interpretation

- This gate tests whether the video input-chain optimization stacks with the per-level tail decoder.
- It does not change COCO accuracy evidence; YUV direct has its own COCO smoke gate and is treated as an E2E video-path optimization.

## Artifacts

- Baseline JSON: `results/json/perlevel_yuv_direct_video_gate_100f_baseline.json`
- Candidate JSON: `results/json/perlevel_yuv_direct_video_gate_100f_candidate.json`
- Summary JSON: `results/json/perlevel_yuv_direct_video_gate_100f.json`
- CSV: `results/raw_csv/perlevel_yuv_direct_video_gate_100f.csv`

