# HALO-Core 卷积优化实验增补 R2

## Material Passport

- Origin Skill: `academic-research-suite / experiment-agent`
- Origin Mode: `run + validate`
- Origin Date: `2026-07-28–2026-07-29`
- Verification Status: `ANALYZED`
- Artifact Integrity: `VERIFIED`
- Version Label: `HC-CONV-ADDENDUM-R2`

## 与既有最终报告的关系

[README_最终报告_R2.md](README_最终报告_R2.md) 记录的是 HALO-Core 结构模型、D4 tail 与 RT7 的主路线闭环。本增补记录在此基础上继续完成的 NCNN 卷积、精确 Exp、mixed-QAT INT8 与最终组合消融。

两套报告的输入精度、父模型或完整视频基线并不完全相同，**不得把其中的延迟直接相减，也不得把两套加速比相乘**。本增补的速度结论只使用 HC-CV15 内部同精度、同视频、同执行器的 baseline↔final 配对。

## 最终路线与双层结论

- Runtime：`HC-CV01 + HC-CV03 + HC-CV04`。
- Model：`HC-CV12 three-island mixed-QAT INT8`。
- 排除：HC-CV05 K2、软件预取、流式 Pack-B、KleidiAI 整网接入、Winograd、预处理—首层卷积融合、全部结构化剪枝候选。
- 部署决策：**KEEP**。
- 严格逐项归因：**DROP / CAUTION**。
- 总标签：`KEEP_DEPLOYMENT_WITH_ATTRIBUTION_CAUTION`。

## 正式完整视频结果

| 指标 | Baseline | Final | 节省 | 加速 |
|---|---:|---:|---:|---:|
| 加权推理均值 | 32.671074 ms | 29.857732 ms | 2.813342 ms | 1.094225× |
| 加权完整管线均值 | 54.786045 ms | 51.997185 ms | 2.788860 ms | 1.053635× |
| 加权完整管线 p95 | 67.307397 ms | 64.450639 ms | 2.856758 ms | 1.044325× |

三个完整公开视频均加速、每场景 3/3 配对获胜、p95 均下降，全部源帧和输出帧完整。

## 精度

- NCNN FP32 COCO val2017 mAP50–95：0.379838604。
- Mixed INT8：0.377211065，差值 -0.002627539。
- mAP50：0.538940318→0.535468176，差值 -0.003472143。
- 精度门禁：KEEP。

不同精度的完整 COCO 墙钟耗时仅作诊断，不得用于速度归因。

## 贡献边界

- HC-CV03/04：正式视频加权贡献 0.410782 ms，可申报。
- HC-CV12 QAT/INT8：正式视频加权贡献 0.425083 ms，可申报。
- HC-CV01 Exp：方向在现有 14 个场景配对中全部为正；稳健描述估计 0.699685 ms。但去 Exp 路线在 R1、R2 均呈双峰，R2 推理 CV=23.570245%，其算术均值不得作为稳定正式贡献。
- 三项描述合计 1.535550 ms；相对整条路线 2.813342 ms 的 1.277792 ms 只记为交互/残差。

机器可读表见 [HC-CONV-ATTRIBUTION-R2.csv](HC-CONV-ATTRIBUTION-R2.csv)。

## 证据规模与位置

- R1：45 次完整视频、64,485 帧。
- R2：20 次、29,460 帧。
- 合计：65 次、93,945 帧。
- R1、R2、最终冻结审计：全部 PASS。
- 详细结果：[HC-CV15/README.md](../HALO-Core_卷积优化证据/HC-CV15/README.md)
- 统计验证：[HC-CV15/VALIDATION.md](../HALO-Core_卷积优化证据/HC-CV15/VALIDATION.md)
- 最终清单：[HC-CONV-FINAL-MANIFEST-R2.txt](../HALO-Core_卷积优化证据/最终冻结/HC-CONV-FINAL-R2/HC-CONV-FINAL-MANIFEST-R2.txt)

最终主清单 SHA-256：`4f2420b4f83daf6fd93bbcb76f0841ee29a7efd7438fe79fd1bf9b3af620d0ce`。
