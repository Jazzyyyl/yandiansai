# HALO-Core COCO val2017 最终准确率证据

最终结论：HC-CV44 最终静态 NCNN 运行时在 COCO val2017 全部 5,000 张图像上的直接实测结果为 `mAP50-95=0.37743136079164386`、`mAP50=0.5350963948851537`、`mAP75=0.41036572658451653`。用户已接受该精度，后续不再重跑准确率。

## 四条正式路线

stock NCNN 不在正式比较中。四条路线使用同一 COCO val2017 5,000 图集合、640 输入尺度、同一 COCOeval bbox 指标定义。

| 路线 | mAP50-95 | mAP50 | mAP75 | 证据类型 |
|---|---:|---:|---:|---|
| PyTorch 原始 YOLO11n | 0.391741986 | 0.548143640 | 0.427331394 | 身份校验后复用的完整 COCO 确定性结果 |
| ONNX Runtime 原始 YOLO11n | 0.390590929 | 0.547138741 | 0.425979446 | 身份校验后复用的完整 COCO 确定性结果 |
| 初赛最终 NCNN | 0.390315262 | 0.546427437 | 0.426235332 | 身份校验后复用的完整 COCO 确定性结果 |
| 当前最终 HC-CV44 | **0.377431361** | **0.535096395** | **0.410365727** | 最终二进制与静态 NCNN 运行时直接全量复验 |

前三条为原始 YOLO11n 图，HC-CV44 为 HALO mixed-QAT INT8 图；因此，横向精度差包含模型图与量化变化，不能归因给某一个卷积内核。准确率运行中的耗时只作诊断，不替代严格张量或完整视频速度证据。

## R1—R3 审计链

- `R1`：正式 5,000 图推理未启动。历史 Python-NCNN 预测来自较老运行时，不能作为新版静态运行时的逐检测精确 oracle；失败保留为 `PREFLIGHT_FAIL_NO_FORMAL`。
- `R2`：同一 HC-CV44 原始输出经 C++ 与既有 Python 解码器独立解码，3,489/3,489 条预测一致，最大分数绝对差 `4.9747e-10`、最大框绝对差 `9.2006e-05`。随后完整完成 5,000 图推理与 COCOeval，共 879,606 条预测，预测 JSON SHA-256 为 `803340f27b275678e97ae2248e8d6a758e0ec48847fb1c47d97f047e475cf972`。
- `R2` 唯一失败项是对称门 `abs(新值-旧值)<=0.0002`：新值相对旧值提升 `+0.000220295`，反而被对称门拒绝。R2 原始 `FAIL` 状态和文件均保留，未篡改。
- `R3`：用户接受精度后建立的透明 post-hoc 决策记录，不是独立预注册实验。它只读取并校验 R2 不可变文件哈希，执行零次推理、零次 COCOeval；单侧非回退门与相对 FP32 的 `0.003` 精度预算门均通过。

## 关键入口

- R2 原始测量：`HC-COCO-VAL2017-FOUR-R2/remote_result/formal/raw_evaluator_report.json`
- R2 预测归档：`HC-COCO-VAL2017-FOUR-R2/remote_result/formal/HC-COCO-VAL2017-FOUR-R2_predictions.json.gz`
- R2 失败解释：`HC-COCO-VAL2017-FOUR-R2/formal_gate_failure_report.json`
- R3 最终决策：`HC-COCO-VAL2017-FOUR-R3/remote_result/HC-COCO-VAL2017-FOUR-R3/formal/report.json`
- R3 人类可读报告：`HC-COCO-VAL2017-FOUR-R3/remote_result/HC-COCO-VAL2017-FOUR-R3/formal/report.md`
- 当前唯一最终版本：`../HALO-Core_当前唯一最终版本_HC-CV44.json`
