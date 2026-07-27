# Open Video Baseline vs Optimized Matrix

This report summarizes real Phytium-side YOLO11n PyTorch baseline and YOLO11n NCNN optimized runs on multiple open videos.

| Scene | Status | Baseline ms/FPS | Optimized ms/FPS | Speedup | Frames | Comparison video |
|---|---|---:|---:|---:|---:|---|
| old_london_street | pass | 279.3836 / 3.5793 | 41.6228 / 24.0253 | 6.7123x | 120 | `/home/thtf/phytium_vision_turbo/videos/output/open_source_demo_gt6/old_london_street_yolo11n_baseline_vs_ncnn640_timesync.mp4` |
| golden_gate_opening | pass | 284.7746 / 3.5115 | 41.0388 / 24.3672 | 6.9392x | 120 | `/home/thtf/phytium_vision_turbo/videos/output/open_source_demo_gt6/golden_gate_opening_yolo11n_baseline_vs_ncnn640_timesync.mp4` |
| hanoi_traffic | pass | 280.5477 / 3.5645 | 42.2631 / 23.6613 | 6.6381x | 120 | `/home/thtf/phytium_vision_turbo/videos/output/open_source_demo_gt6/hanoi_traffic_yolo11n_baseline_vs_ncnn640_timesync.mp4` |
| corner_madison_chicago | pass | 279.6712 / 3.5756 | 41.1818 / 24.2826 | 6.7911x | 120 | `/home/thtf/phytium_vision_turbo/videos/output/open_source_demo_gt6/corner_madison_chicago_yolo11n_baseline_vs_ncnn640_timesync.mp4` |

Use these videos as visual evidence only. COCO val2017 full remains the accuracy evidence.

