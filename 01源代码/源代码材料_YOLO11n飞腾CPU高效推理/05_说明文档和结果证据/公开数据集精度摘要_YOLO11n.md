# 公开数据集精度摘要（YOLO11n 主线）

本摘要仅保留 YOLO11n 主线和进入消融分析的量化路线，公开数据集精度以 COCO val2017 为依据。

| 路线 | 数据集 | mAP50 | mAP50-95 | precision | recall | 平均推理耗时 |
|---|---|---:|---:|---:|---:|---:|
| YOLO11n PyTorch FP32 | COCO val2017 full | 0.548144 | 0.391742 | 0.651954 | 0.504557 | 293.33 ms/img |
| YOLO11n + NCNN FP32 + 640 | COCO val2017 full | 0.546427 | 0.390315 | 0.647777 | 0.499602 | 37.45 ms/img |
| YOLO11n + NCNN FP32 + 576 | COCO val2017 full | 0.531820 | 0.378045 | 0.645366 | 0.487439 | 29.73 ms/img |
| YOLO11n ORT INT8 QDQ | COCO val2017 subset-1000 | 0.508113 | 0.357083 | 0.590346 | 0.476204 | 72.76 ms/img |

结论：

- 默认交付路线为 YOLO11n + NCNN FP32 + 640，在 mAP50-95 基本保持的前提下显著降低推理耗时。
- YOLO11n + NCNN FP32 + 576 作为速度优先候选保留。
- INT8/QDQ 量化模型已纳入提交包，但当前速度和精度权衡不优于 NCNN FP32，因此不作为最终默认路线。

可回溯原始文件：

- results/json/val_coco_val2017_full_yolo11n_pt.json
- results/json/val_coco_val2017_full_yolo11n_ncnn_fp32.json
- results/json/val_coco_val2017_full_yolo11n_ncnn_img576_specific.json
- results/json/val_coco_val2017_1000_yolo11n_ort_int8_qdq.json

