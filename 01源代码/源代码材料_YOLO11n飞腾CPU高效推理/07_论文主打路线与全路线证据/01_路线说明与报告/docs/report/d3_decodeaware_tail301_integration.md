# D3 DecodeAware RegMax12-Aware Tail301 Integration

Updated: 2026-06-14 00:57

## Objective

Integrate Direction 1 `tail301_fast` postprocess optimization into the Direction 3 `DecodeAware9 ft20` NCNN branch.

The previous tail decoder assumed YOLO11n RegMax16 raw tail shape `4 * 16 + 80 = 144`. `DecodeAware9` and DRP12B export raw tail blob `301` as `4 * 12 + 80 = 128`, so the decoder had to become RegMax-aware.

## Implementation

- Added `DflDecodeConfig` in `src/ncnn/yolo_tail_decode.*`.
- `tail301_fast` now infers `regmax = (tail_features - 80) / 4` when `--dfl-regmax 0`.
- Added optional decode centers:
  - default linear centers: `0..regmax-1`;
  - range-preserving centers: `--dfl-rp-range`;
  - explicit centers: `--dfl-centers`.
- Extended these runners:
  - `ncnn_tensor_e2e`
  - `ncnn_video_e2e`
  - `ncnn_tail_decode_predict`
- Added scripts:
  - `scripts/122_d3_decodeaware_tail301_e2e.sh`
  - `scripts/123_d3_decodeaware_tail301_consistency.sh`

## DFL Layout And Center Audit

The exported NCNN graph uses raw blob `301 -> Slice 48/80 -> Reshape 6804x12x4 -> Permute -> Softmax -> 1x1 Conv`.

Empirical consistency against the exported `out0` path:

| Tail decode config | Baseline / fast predictions | Match ratio | Mean IoU | Min IoU | Score MAE | Read |
|---|---:|---:|---:|---:|---:|---|
| `coord_bin`, RegMax12, linear `0..11` | `236 / 236` | `1.000000` | `0.992657` | `0.968246` | `0.0001496` | selected |
| `coord_bin`, centers `0 1 2 3 4 5 6 7 8 9 12 15` | `236 / 236` | `1.000000` | `0.967808` | `0.869426` | `0.0001496` | audit only |
| `coord_bin`, RP range 15 | `236 / 236` | `1.000000` | `0.749140` | `0.558589` | `0.0001496` | wrong for this export |
| `bin_coord`, RegMax12 | `236 / 737` | `1.000000` | `0.395928` | `0.109044` | `0.075431` | wrong layout |

Conclusion: the current exported NCNN `out0` decode subgraph is best matched by RegMax12 with linear centers `0..11`. If the export pipeline is later changed to embed the training-time DecodeAware centers, the `--dfl-centers` argument should be changed accordingly.

## Tensor E2E Result

Input tensors: `results/ablation/ncnn_video_input_tensors_img576.bin`, 100 frames, input size `576`, threads `8`, packing `1`, runs `3`.

| Model | out0 total ms | tail301 total ms | Total gain | out0 post ms | tail301 post ms | Tail shape | RegMax |
|---|---:|---:|---:|---:|---:|---|---:|
| `yolo11n_576_baseline` | `28.1369` | `27.1747` | `3.42%` | `0.9235` | `1.5321` | `6804x144` | `16` |
| `drp12b_train10k_e20ft50` | `27.5754` | `26.5207` | `3.82%` | `0.9074` | `1.5283` | `6804x128` | `12` |
| `decodeaware9_ft20` | `27.6140` | `26.6195` | `3.60%` | `0.9040` | `1.4909` | `6804x128` | `12` |

Important interpretation: the handwritten tail decoder is slower than decoding already-produced `out0`, but extracting `301` skips the NCNN graph decode subgraph. The net tensor E2E path is therefore faster.

## Full-Video E2E Result

Video: `videos/input/contest_desc_demo_150.mp4`, 100 frames, input size `576`, threads `8`, packing `1`, draw `0`.

| DecodeAware9 route | Total ms/frame | FPS | Inference ms | Postprocess ms | Output shape |
|---|---:|---:|---:|---:|---|
| `out0_baseline` | `38.4523` | `26.0062` | `28.7107` | `0.9070` | `6804x84` |
| `tail301_fast` | `37.0403` | `26.9977` | `26.7241` | `1.5014` | `6804x128` |

Video E2E speedup: `1.0381x`, latency reduction `3.67%`.

## Decision

`RegMax12-aware tail301_fast` is integrated for the DecodeAware9 NCNN branch.

Default deployment setting for the current exported model:

```bash
--output-profile tail301_fast --dfl-layout coord_bin --dfl-regmax 12
```

Do not pass the training-time center list for the current NCNN artifact unless the export graph is regenerated to use the same centers. The current graph-compatible tail path uses linear centers `0..11`.

## Evidence

- Tensor E2E: `results/json/d3_decodeaware_tail301_e2e.json`
- Prediction consistency: `results/json/d3_decodeaware9_tail301_consistency.json`
- Center/layout audits: `results/json/d3_decodeaware9_tail301_consistency_*`
- Video out0 E2E: `results/json/d3_decodeaware9_out0_video_e2e_100f.json`
- Video tail301 E2E: `results/json/d3_decodeaware9_tail301_video_e2e_100f.json`

