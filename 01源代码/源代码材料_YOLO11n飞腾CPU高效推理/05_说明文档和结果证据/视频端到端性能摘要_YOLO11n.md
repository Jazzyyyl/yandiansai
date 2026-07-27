# 视频端到端性能摘要（YOLO11n 主线）

正式演示视频由飞腾 CPU 真实推理生成，左侧为 YOLO11n PyTorch FP32，右侧为 YOLO11n + NCNN FP32 + 640。

| 视频 | 优化前 | 优化后 | 加速比 | 帧数 |
|---|---:|---:|---:|---:|
| golden_gate_opening | 284.7746 ms / 3.5115 FPS | 41.0388 ms / 24.3672 FPS | 6.9392x | 120 |
| hanoi_traffic | 280.5477 ms / 3.5645 FPS | 42.2631 ms / 23.6613 FPS | 6.6381x | 120 |
| old_london_street | 279.3836 ms / 3.5793 FPS | 41.6228 ms / 24.0253 FPS | 6.7123x | 120 |

可回溯原始文件：

- results/json/open_video_gt6_formal_best3.json
- results/raw_csv/open_video_gt6_formal_best3.csv
- docs/report/open_video_gt6_formal_best3.md

