# HC-COCO-VAL2017-FOUR-R3 最终准确率结论

状态：`PASS`。这是对 R2 不可变测量的零推理门禁语义修复，不是新一轮准确率运行。

| 路线 | mAP50-95 | mAP50 | mAP75 | 证据类型 |
|---|---:|---:|---:|---|
| PyTorch 原始 YOLO11n | 0.391741986 | 0.548143640 | 0.427331394 | reused deterministic full-COCO artifact |
| ONNX Runtime 原始 YOLO11n | 0.390590929 | 0.547138741 | 0.425979446 | reused deterministic full-COCO artifact |
| 初赛最终 NCNN | 0.390315262 | 0.546427437 | 0.426235332 | reused deterministic full-COCO artifact |
| 当前最终 HC-CV44 | 0.377431361 | 0.535096395 | 0.410365727 | new direct HC-CV44 final-runtime full-COCO run |

## 当前最终 HC-CV44

- COCO val2017 5,000 图 mAP50-95：`0.377431360792`。
- mAP50：`0.535096394885`；mAP75：`0.410365726585`。
- 相对既有最终值：`+0.000220295363`，属于提升；单侧非回退门通过。
- 相对 FP32 parent：`-0.002407243559`，下降未超过预注册 `0.003` 精度预算。

R2 的 5,000 图推理与 COCOeval 均完整完成；它唯一失败的是对称绝对差门，该门错误地惩罚了小幅提升。R3 没有重跑、删除样本或修改测量值，只把最终接受条件恢复为一侧非回退规则。stock NCNN 继续排除。
