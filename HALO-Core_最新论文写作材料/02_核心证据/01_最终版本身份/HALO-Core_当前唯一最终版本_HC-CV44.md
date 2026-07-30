# HALO-Core 当前唯一最终版本冻结声明：HC-CV44

冻结日期：2026-07-30（Asia/Shanghai）  
状态：`FINAL_DEPLOYMENT / KEEP`  
唯一最终版本：`HC-CV44 conv2 shape-first outlined-H10`

## 1. 最终决策

HALO-Core 后续所有代码整理、横向对比、论文、答辩和提交材料，均以 **HC-CV44** 作为当前唯一最终性能版本。

- 最新正式性能主值：**26.673231 ms/帧**。
- 指标名称：三段完整源视频中的**加权推理段均值**，不是完整视频管线总耗时。
- 最终二进制直接复验的完整 COCO val2017（5,000 图）精度：**mAP50-95=0.377431361**，**mAP50=0.535096395**，**mAP75=0.410365727**。
- 用户已明确接受该精度，故不再以 31.699122 ms / mAP50-95=0.389251 的历史高精度里程碑作为当前最终版本。

## 2. 冻结身份

| 项目 | 冻结值 |
|---|---|
| 最终实验 ID | `HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3` |
| 最终决策 | `KEEP_VIDEO_CONV2_SHAPE_FIRST` |
| 最终热路径 | conv2 shape-first + outlined H10 |
| 部署父版本 | HC-CV40 conv7 sparse-padding outlined |
| 模型路线 | HC-CV12 three-island mixed-QAT INT8 及其后续冻结图 |
| 输入尺寸 | 640×640 |
| NCNN commit | `56775de50990ab7f16627efdcf5529b49541206f` |
| param SHA-256 | `0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384` |
| bin SHA-256 | `256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b` |
| 最终视频 runner SHA-256 | `6f958cc808ac3a23448a7c5c94c409c2d5c623376f5a8b362ded6f47c0903dc4` |

累计源码补丁：`HALO-Core_专家意见整改包/submission/patches/HC-CV44-CUMULATIVE-SOURCE-R1.patch`。

## 3. 最终速度

### 3.1 权威部署主值：完整视频中的推理段

测试覆盖三个公开视频、每条路线每场景 3 次配对重启，共计 25,794 个已计时帧；输入 640、CPU 0–7、8 推理线程、packing=1、warmup=5，且启用读取、预处理、解码、NMS、绘制和编码。

| 指标 | HC40 父版本 | HC-CV44 最终版 | 结果 |
|---|---:|---:|---:|
| 加权推理段均值 | 27.378968 ms | **26.673231 ms** | 节省 0.705737 ms，1.026459× |
| 加权完整管线均值 | 49.548530 ms | **48.864424 ms** | 1.014000× |
| 加权完整管线 P95 | 62.130437 ms | **61.389746 ms** | 无回退 |

三个场景均为 3/3 配对获胜；输出视频帧语义一致。

### 3.2 fixed100 辅助正式口径

| 指标 | HC-CV44 |
|---|---:|
| 9 次重启 mean | **29.132689 ms** |
| mean p50 | 28.866678 ms |
| mean p95 | 31.071056 ms |
| restart CV | 0.302209% |
| 相对 HC40 父版本的配对 mean 节省 | 0.816556 ms |

fixed100 的注册输出逐字节一致，9/9 重启有效。该口径用于固定输入稳定性和相邻 A/B；不得与 26.673231 ms 的视频推理段混为同一个统计量。

## 4. 最终精度

| 数据集/指标 | FP32 父模型 | HC-CV44 最终二进制直接复验 | 差值 |
|---|---:|---:|---:|
| COCO val2017 5,000 图 mAP50-95 | 0.379838604 | **0.377431361** | -0.002407244 |
| COCO val2017 5,000 图 mAP50 | 0.538940318 | **0.535096395** | -0.003843924 |

R2 完成了 5,000 图推理与 COCOeval，得到上述直接实测值；它只因“绝对差 ≤0.0002”的对称门会惩罚 `+0.000220295` 的提升而保留为 `VALID_MEASUREMENT_GATE_FAIL`。R3 未运行模型、未重做 COCOeval，只在不可变 R2 证据上使用单侧非回退门并通过。相对 FP32 父模型下降 `0.002407244`，仍在原定 `0.003` mAP50-95 预算内，用户已接受为最终精度。

## 5. 与历史版本的边界

| 版本 | 状态 | 合法用途 |
|---|---|---|
| PyTorch 203.47 ms | 历史起点 | 初赛系统演进叙事 |
| ORT 68.463 ms / strict-forward 58.951 ms | 横向基线 | 必须标明各自计时边界 |
| 初赛 NCNN 36.9476 ms | 初赛最终版本 | 历史部署终点 |
| 31.699122 ms / mAP50-95=0.389251 | 历史高精度里程碑 | 高精度 profile、旧 fixed100 检测级证据 |
| **HC-CV44 26.673231 ms / mAP50-95=0.377431** | **当前唯一最终版本** | 最终性能路线与后续全部材料 |

31.699122 ms 与 26.673231 ms 的模型、精度和计时边界不同，不能直接相减得到单项加速。四条路线的最终横向总表必须在统一协议下重新测量后再计算总加速。

## 6. 停止点

HC52 虽通过 fixed100 门，但完整视频门失败；HC54–HC57 未形成可晋级候选。因此，后续实验结束后的部署版本仍为 HC-CV44，不叠加任何未通过视频门的局部收益。

## 7. 权威证据入口

- `HALO-Core_卷积优化证据/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R3.report.json`
- `HALO-Core_卷积优化证据/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-R1/HC-CV44-CONV2-FIXED100-R1.json`
- `HALO-Core_卷积优化证据/HC-CV15/artifacts/HC-CV15-DEPLOYMENT-AND-ATTRIBUTION-DECISION-R2.json`
- `HALO-Core_HC-CV54-57完整执行结果.md`
- `HALO-Core_COCO准确率证据/HC-COCO-VAL2017-FOUR-R2/remote_result/formal/raw_evaluator_report.json`
- `HALO-Core_COCO准确率证据/HC-COCO-VAL2017-FOUR-R3/remote_result/HC-COCO-VAL2017-FOUR-R3/formal/report.json`
- `HALO-Core_当前唯一最终版本_HC-CV44.json`
