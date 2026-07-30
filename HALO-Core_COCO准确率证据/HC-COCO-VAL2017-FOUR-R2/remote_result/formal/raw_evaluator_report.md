# HC-COCO-VAL2017-FOUR-R1 正式准确率结果

状态：`FAIL`。COCO val2017 全量 5,000 张；stock NCNN 不进入正式比较。

| 路线 | mAP50-95 | mAP50 | mAP75 | 证据类型 |
|---|---:|---:|---:|---|
| PyTorch 原始 YOLO11n | 0.391741986 | 0.548143640 | 0.427331394 | reused deterministic full-COCO artifact |
| ONNX Runtime 原始 YOLO11n | 0.390590929 | 0.547138741 | 0.425979446 | reused deterministic full-COCO artifact |
| 初赛最终 NCNN | 0.390315262 | 0.546427437 | 0.426235332 | reused deterministic full-COCO artifact |
| 当前最终 HC-CV44 | 0.377431361 | 0.535096395 | 0.410365727 | new direct HC-CV44 final-runtime full-COCO run |

## HC-CV44 最终运行时复验

- 参考 mAP50-95：`0.377211065428`。
- 本次直接复验：`0.377431360792`。
- 差值：`+0.000220295363`；预注册容差：`±0.0002`。
- 预测数：`879606`。

前三条路线与 HC-CV44 共享同一 COCO val2017 5,000 图集合和 COCO AP 定义；但 HC-CV44 使用自研 HALO 图与 mixed INT8/FP16，因此跨模型精度差包含模型/量化变化，不能归因给运行时卷积内核。准确率运行中的耗时只作诊断，不替代统一速度实验。
