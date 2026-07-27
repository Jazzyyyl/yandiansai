# Operator Time Priority Map

Updated: 2026-06-17 03:12:24

## 结论

先按真实耗时排序后，AOR fast-math 不应作为全图替换路线；它只适合 DFL/Softmax 这类 `exp(logit - max)` 热区。
当前默认视频推理中，`decode/DFL` 只占约 2%，而 NCNN 内部 `conv + swish + layout` 占推理主体。
因此下一轮优化优先级应是：`layout/concat/slice/export-tail`、`Conv/Swish 融合或近似`、`预处理 YUV direct/NEON`，AOR 保留在 DFL+TopK 融合压力场景。

## Pipeline Stage Breakdown

| Route | Stage | Mean ms | Share of total |
|---|---|---:|---:|
| YOLO11n NCNN video | read | 3.041 | 6.39% |
| YOLO11n NCNN video | preprocess | 4.413 | 9.28% |
| YOLO11n NCNN video | inference | 36.761 | 77.30% |
| YOLO11n NCNN video | decode | 0.924 | 1.94% |
| YOLO11n NCNN video | nms | 0.002 | 0.00% |
| YOLO11n NCNN video | draw | 0.018 | 0.04% |
| YOLO11n NCNN video | encode | 2.399 | 5.05% |
| R7D2-672 multi-tail video | read | 3.025 | 6.20% |
| R7D2-672 multi-tail video | preprocess | 4.752 | 9.73% |
| R7D2-672 multi-tail video | inference | 37.448 | 76.70% |
| R7D2-672 multi-tail video | decode | 1.014 | 2.08% |
| R7D2-672 multi-tail video | nms | 0.002 | 0.00% |
| R7D2-672 multi-tail video | draw | 0.015 | 0.03% |
| R7D2-672 multi-tail video | encode | 2.569 | 5.26% |

## NCNN Source-Level Operator Breakdown

- Source timer profile: `results/json/ncnn_source_timers_yolo11n_640.json`
- Bench mean: `36.0808 ms`

| Operator group | Share inside NCNN inference | Approx ms/frame on selected video route | Calls | Shapes |
|---|---:|---:|---:|---:|
| conv | 66.33% | 24.382 | 24300 | 27 |
| swish | 13.04% | 4.792 | 23100 | 18 |
| concat | 12.81% | 4.708 | 13800 | 30 |
| slice | 5.87% | 2.158 | 7200 | 14 |
| convert_packing | 1.15% | 0.421 | 1807 | 10 |
| depthwise_conv | 0.81% | 0.296 | 2100 | 7 |
| split | 0.01% | 0.004 | 9000 | 12 |

## Raw Time Ranking

This table ignores implementation difficulty and only answers: where is the time currently going?

| Rank | Target | Measured ms | Total share | Evidence |
|---:|---|---:|---:|---|
| 1 | Convolution kernels | 24.678 | 51.89% | source_timer conv+dwconv share |
| 2 | NCNN layout ops: concat/slice/packing | 7.291 | 15.33% | source_timer concat+slice+packing share |
| 3 | Video read+encode wrapper | 5.440 | 11.44% | video_e2e read+encode timing |
| 4 | Swish/SiLU activation chain | 4.792 | 10.08% | source_timer swish share |
| 5 | Video preprocess | 4.413 | 9.28% | video_e2e preprocess timing |
| 6 | DFL decode / score sigmoid / NMS tail | 0.925 | 1.95% | video_e2e decode+nms and aor_dfl12 microbench |

## Optimization Priority

This table adds a conservative local-speedup assumption to estimate realistic E2E upside.

| Rank | Target | Route | Measured ms | Total share | Assumed local speedup | Est. saved ms | Est. E2E speedup | AOR fit | Decision |
|---:|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | NCNN layout ops: concat/slice/packing | export/head layout rewrite + native tail | 7.291 | 15.33% | 1.50x | 2.430 | 1.0539x | low | P0: highest non-conv structural target |
| 2 | Convolution kernels | shape-specific NCNN/ACL/kernel tuning | 24.678 | 51.89% | 1.08x | 1.828 | 1.0400x | none | P0/P1: largest absolute share |
| 3 | Video preprocess | YUV direct + resize + normalize + CHW fusion | 4.413 | 9.28% | 1.30x | 1.018 | 1.0219x | none | P1: worthwhile if real video route matters |
| 4 | Swish/SiLU activation chain | Conv+Swish epilogue or FastSiLU with KD gate | 4.792 | 10.08% | 1.25x | 0.958 | 1.0206x | negative for official AOR | P1: do not use AOR sigmoid directly |
| 5 | Video read+encode wrapper | avoid BGR roundtrip or exclude non-AI wrapper from benchmark | 5.440 | 11.44% | 1.20x | 0.907 | 1.0194x | none | P2: benchmark policy / demo path |
| 6 | DFL decode / score sigmoid / NMS tail | AOR DFL + TopK + candidate batch fusion | 0.925 | 1.95% | 1.18x | 0.144 | 1.0030x | high for DFL only | P2: not default unless dense candidates |

## AOR Fast-Math Interpretation

- official AOR `exp_neg` vs NCNN exp: `1.7791x`.
- official AOR `softmax12` vs NCNN softmax12: `1.2158x`.
- official AOR `dfl12` vs NCNN dfl12: `1.1838x`.
- official AOR `swish` vs NCNN swish: `0.7663x`，低于 1，不能替换 Swish。

这解释了正式 gate 的现象：AOR 在 DFL microbench 上很强，但 DFL decode 在默认视频 E2E 中占比太小；只有把 DFL 与候选筛选、TopK、tail layout 融合，让一次 kernel 处理更多连续数据，才可能把 microbench 收益转成 E2E 收益。

## Next Actions

1. 先做 `concat/slice/convert_packing` 归因：定位是检测头 reshape/tail 还是主干 C2f concat，并尝试 export/head layout 改写。
2. 对 `Conv + Swish` 做真实 source-level 方案：不是全局 AOR sigmoid，而是 epilogue 融合或低误差 FastSiLU，并必须过 COCO gate。
3. 预处理继续推进 YUV direct + NEON + 多线程，目标至少节省 `0.5 ms/frame`，否则不进主线。
4. AOR 只保留在 `DFL + pre-DFL TopK + batch softmax` 融合实验，不再做全图 fast-math 替换。

## Artifacts

- JSON: `results/json/operator_time_priority.json`
- CSV: `results/raw_csv/operator_time_priority.csv`

