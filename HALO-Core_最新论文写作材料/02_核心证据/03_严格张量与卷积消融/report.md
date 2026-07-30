# HC-TENSOR-ABLATION-FOUR-R1 正式结果

结论：全部预注册门通过。正式横向比较严格限定为四条路线，未把 stock NCNN 列为第五条路线。

固定输入为 96 个 `3×640×640` little-endian FP32 张量，三段视频各均匀分层抽取 32 帧；文件 SHA-256 为 `6a8aad49847089cac79ccbe835f459c5971da57adf1e76f3bb2cfe93ba28f737`。

## 四路线原始前向

| 路线 | 重启均值中位数 (ms) | p50 (ms) | p95 (ms) | 重启 CV | 最终版相对加速 |
|---|---:|---:|---:|---:|---:|
| PyTorch 原始 YOLO11n | 212.491 | 211.924 | 225.029 | 0.66% | 8.373x |
| ONNX Runtime 原始 YOLO11n | 58.231 | 57.436 | 61.267 | 0.28% | 2.294x |
| 初赛最终 NCNN | 35.649 | 35.047 | 38.247 | 0.21% | 1.405x |
| 当前最终 HC-CV44 | 25.379 | 24.885 | 28.056 | 3.10% | 1.000x |

边界提醒：前三条路线在图内产生 `84×8400` 解码预测，HC-CV44 输出三尺度 HALO 原始头并在图外做 D4 解码；因此上表是各部署图的原始前向速度，不把跨图差值伪装为纯卷积收益。

## NCNN 等语义终点（前向 + 解码 + class-aware NMS）

| 路线 | 前向 (ms) | 解码 (ms) | NMS (ms) | 语义核心 (ms) |
|---|---:|---:|---:|---:|
| 初赛最终 NCNN | 35.383 | 0.886 | 0.005 | 36.269 |
| 当前最终 HC-CV44 | 25.326 | 0.920 | 0.005 | 26.252 |

等语义口径下，初赛 NCNN → HC-CV44 节省 `10.018 ms`（`27.62%`），加速 `1.382x`。

## 单变量卷积消融

| 优化 | 配对重启 | 中位节省 (ms) | 中位降幅 | 胜场 |
|---|---:|---:|---:|---:|
| Conv1 飞腾定向实现 | 6 | 1.081 | 3.42% | 6/6 |
| Conv7 稀疏 padding 路径 | 6 | 0.556 | 1.82% | 6/6 |
| Conv2 shape-first outlined 路径 | 6 | 0.856 | 2.86% | 6/6 |

三项卷积均固定最终图、权重、96 张量、线程、packing 和注册输出；HC24→HC44 的 `20/21/out0` 在全部张量上逐字节一致。各项存在父版本交互，不能与框架迁移或线程收益机械相加。

## 线程扩展性（诊断，非可加贡献）

| 线程 | 中位均值 (ms) | 相对 1 线程加速 | 并行效率 |
|---:|---:|---:|---:|
| 1 | 87.313 | 1.000x | 100.0% |
| 2 | 50.270 | 1.737x | 86.8% |
| 4 | 33.855 | 2.579x | 64.5% |
| 8 | 29.346 | 2.975x | 37.2% |

## 一致性与兼容性

- PyTorch 与 ORT 对全部 96 张量的整体余弦相似度为 `1.000000000000`，mean-abs=`2.3203105e-06`，max-abs=`0.015197754`。
- 当前最终准确率继续冻结为 COCO mAP50-95=`0.377211065`；该实验只改变测速输入，不重新选择模型。
- `preliminary runtime + final model` 的最终 `out0` 与 HC24 不一致，因此没有虚构“纯模型收益”；该组合只保留为失败兼容性探针。
- packing=0 与关闭全部 NCNN FP16 选项均无法完成 extract；HC-CV44 是 mixed INT8/FP16 部署，二者不能命名为可比的“严格 FP32 版本”。

## 预注册门

- `exactly_four_routes_no_stock`: PASS
- `four_independent_restarts_per_route`: PASS
- `shared_tensor_sha256_and_count`: PASS
- `main_restart_cv_le_5_percent`: PASS
- `pytorch_ort_all96_finite_and_close`: PASS
- `accepted_hc24_to_hc44_outputs_byte_identical`: PASS
- `invalid_preliminary_runtime_plus_final_model_excluded`: PASS
- `six_pairs_per_isolated_convolution`: PASS
- `thread_scaling_three_restarts_each`: PASS
- `frozen_final_accuracy_accepted`: PASS
