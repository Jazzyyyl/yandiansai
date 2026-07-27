# 优化前后对比演示视频筛选说明

## 目的

为提交材料准备多段“优化前后鲜明对比”的演示视频。所有视频均在飞腾 CPU 机器上使用同一输入源、同一 YOLO11n 主线模型进行真实推理生成：

- 优化前：YOLO11n PyTorch FP32
- 优化后：YOLO11n + NCNN FP32 + 640
- 视频左侧为优化前，右侧为优化后，叠加实时 ms/frame、FPS、处理帧数和加速比。

## 短帧筛选结果

先对 7 个公开开源视频进行 30 帧短测，筛选加速比超过 6x 的候选。短测中有 4 个候选超过 6x：

| 视频 | 加速比 | 结论 |
|---|---:|---|
| old_london_street | 6.6460x | 进入正式 120 帧验证 |
| golden_gate_opening | 6.5775x | 进入正式 120 帧验证 |
| hanoi_traffic | 6.5634x | 进入正式 120 帧验证 |
| corner_madison_chicago | 6.3340x | 进入正式 120 帧验证，但画面片头较长，仅作备份 |

完整短测结果见 `results/json/open_video_candidate_screen_matrix.json` 与 `docs/report/open_video_candidate_screen_matrix.md`。

## 正式 120 帧结果

正式视频每段输出为 18 秒、1280x720、30 FPS，同步展示优化前后推理结果。

| 视频 | PyTorch FP32 | NCNN FP32 640 | 加速比 | 推荐用途 |
|---|---:|---:|---:|---|
| golden_gate_opening | 284.7746 ms / 3.5115 FPS | 41.0388 ms / 24.3672 FPS | 6.9392x | 正式展示 |
| hanoi_traffic | 280.5477 ms / 3.5645 FPS | 42.2631 ms / 23.6613 FPS | 6.6381x | 正式展示 |
| old_london_street | 279.3836 ms / 3.5793 FPS | 41.6228 ms / 24.0253 FPS | 6.7123x | 正式展示 |
| corner_madison_chicago | 279.6712 ms / 3.5756 FPS | 41.1818 ms / 24.2826 FPS | 6.7911x | 备份证据 |

说明：`corner_madison_chicago` 的速度指标很好，但前段为片头画面，不如前三段适合评委直观看检测效果，因此只作为备份材料。

## 推荐提交文件

推荐提交以下 3 个视频：

- `dist/final_upload/comparison_videos_gt6/best3_recommended/golden_gate_opening_yolo11n_baseline_vs_ncnn640_timesync.mp4`
- `dist/final_upload/comparison_videos_gt6/best3_recommended/hanoi_traffic_yolo11n_baseline_vs_ncnn640_timesync.mp4`
- `dist/final_upload/comparison_videos_gt6/best3_recommended/old_london_street_yolo11n_baseline_vs_ncnn640_timesync.mp4`

备份视频：

- `dist/final_upload/comparison_videos_gt6/corner_madison_chicago_yolo11n_baseline_vs_ncnn640_timesync.mp4`

质量检查文件：

- `dist/final_upload/comparison_videos_gt6/contact_sheet_gt6.jpg`
- `dist/final_upload/comparison_videos_gt6/video_qa_gt6.json`

## 复现命令

在飞腾机器 `/home/thtf/phytium_vision_turbo` 下执行：

```bash
export PYTHON_BIN=/home/thtf/project_venv/.venv/bin/python
export MAX_FRAMES=120
export DURATION=18
export OUTPUT_FPS=30
export OUT_DIR=/home/thtf/phytium_vision_turbo/videos/output/open_source_demo_gt6

TAG=golden_gate_opening \
VIDEO=/home/thtf/phytium_vision_turbo/videos/input/open_source_candidates/golden_gate_opening.ogv \
ATTRIBUTION="Wikimedia Commons Golden Gate Bridge Opening video." \
bash scripts/216_run_open_video_comparison.sh

TAG=hanoi_traffic \
VIDEO=/home/thtf/phytium_vision_turbo/videos/input/open_source/hanoi_traffic.ogv \
ATTRIBUTION="Wikimedia Commons Hanoi traffic video." \
bash scripts/216_run_open_video_comparison.sh

TAG=old_london_street \
VIDEO=/home/thtf/phytium_vision_turbo/videos/input/open_source_candidates/old_london_street.webm \
ATTRIBUTION="Wikimedia Commons Old London Street Scenes video." \
bash scripts/216_run_open_video_comparison.sh
```

汇总结果：

```bash
$PYTHON_BIN src/analysis/summarize_open_video_comparison_matrix.py \
  --tags golden_gate_opening,hanoi_traffic,old_london_street \
  --json-dir results/json \
  --video-dir "$OUT_DIR" \
  --out-json results/json/open_video_gt6_formal_best3.json \
  --out-csv results/raw_csv/open_video_gt6_formal_best3.csv \
  --out-md docs/report/open_video_gt6_formal_best3.md
```


