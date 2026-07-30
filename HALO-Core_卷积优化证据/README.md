# HALO-Core 卷积优化执行证据

## Material Passport

- Origin Skill: `academic-research-suite / experiment-agent`
- Origin Mode: `run + validate`
- Origin Date: `2026-07-28–2026-07-29`
- Verification Status: `ANALYZED`
- Version Label: `HC-CONV-EXEC-R2`
- Artifact Integrity: `VERIFIED`（R1、R2 与最终冻结审计均通过）

本目录保存 [卷积优化计划](../HALO-Core_卷积优化调研与48小时实验计划.md) 的实际执行证据。计划不是结果；只有进入本目录、带原始逐轮数据和门禁结论的实验才能用于最终贡献计算。

最终采用双层结论：

- **部署 KEEP**：`HC-CV01 + HC-CV03 + HC-CV04 + HC-CV12 mixed-QAT INT8`，HC-CV05 K2 排除。统一完整视频口径下，推理 `32.671074→29.857732 ms`，节省 `2.813342 ms`、`1.094225×`；完整管线 `1.053635×`，p95 `1.044325×`。
- **严格逐项归因 DROP/CAUTION**：9 个“场景×优化”格中 8 个通过；`loo_no_exp` 在两轮均出现双峰慢运行，故 HC-CV01 只报告正方向和稳健描述估计，不报告不稳定的算术均值贡献。

详细解释见 [HC-CV15 正式验证](HC-CV15/README.md)；最终清单见 [HC-CONV-FINAL-MANIFEST-R2.txt](最终冻结/HC-CONV-FINAL-R2/HC-CONV-FINAL-MANIFEST-R2.txt)。

## 固定规则

1. 正式父版本为 `HC-CV00` 干净重建的 HALO-RT7。
2. 每个候选必须填写 `parent_id` 和 `only_change`，并保存源码 patch、编译命令、二进制/模型/输入 SHA-256。
3. 性能按 AB/BA/AB 或 ABBA/BAAB 交替顺序测量；内部层计时不得冒充正式全流程计时。
4. `KEEP` 需要正确性、稳定性与速度门禁全部通过；失败路线保留为 `DROP/HOLD/INVALID` 证据。
5. 最终组合必须做 singleton、累计和 leave-one-out 消融，不能把交互收益重复分配给多个优化。

## 当前远端根目录

- 干净源码：`/home/thtf/opt/halo_conv_20260728/`
- 原始实验：`/home/thtf/phytium_vision_turbo/results/halo_conv/`
- 最终模型：`results/halo_conv/HC-CV12-QAT/mixed_int8_r1/halo_packed_raw.mixed_int8.ncnn.{param,bin}`
- 最终执行器：`results/halo_conv/HC-CV15/HC-CV15-FORMAL-VIDEO-R1/bin/halo_video_e2e_1x1`
- 固定输入：`results/ablation/ncnn_video_input_tensors.bin`
- 最终冻结：`results/halo_conv/HC-CONV-FINAL-R2/`

## 实验状态

| ID | 父版本 | 唯一变量 | 当前状态 | 证据 |
|---|---|---|---|---|
| HC-CV00 | 历史 HC-RT7 | 从 commit + archived patch 干净重建 | **KEEP_BASELINE** | [HC-CV00](HC-CV00/README.md) |
| HC-CV01 | HC-CV00 | NCNN PR #6659 精确 FP16 exp | **KEEP** | [HC-CV01](HC-CV01/README.md) |
| HC-CV02 | HC-CV00 | lane-FMA / 双输出 pack 归因 | **DROP lane；PROMOTE op2** | [HC-CV02](HC-CV02/README.md) |
| HC-CV03 | HC-CV00 | 双输出 pack 输入复用 | **KEEP，+0.980943 ms** | [HC-CV03](HC-CV03/README.md) |
| HC-CV04 | HC-CV03 | 空间分块 N6 | **KEEP，+0.398955 ms** | [HC-CV04](HC-CV04/README.md) |
| HC-CV05 | HC-CV04 | K2 展开；软件预取 | **DROP_IN_FINAL**；早期 +0.080412 ms，但最终条件贡献为负，删 K2 后再省 0.143952 ms | [HC-CV05](HC-CV05/README.md) |
| HC-CV06 | HC-CV00 | RT7-v2 累计整网门禁 | **KEEP，+1.460310 ms** | [HC-CV06](HC-CV06/README.md) |
| HC-CV07 | HC-CV00 | 流式 Pack-B | **DROP，0.9755×** | [HC-CV07](HC-CV07/README.md) |
| HC-CV08 | HC-CV00 / HC-CV05 | KleidiAI 转换含税 Oracle 与整网接入 | **DROP，整网 0.942816×** | [HC-CV08](HC-CV08/README.md) |
| HC-CV09 | HC-CV05 | Winograd F43/F63/SGEMM 完整分支选择 | **DROP，无形状过门禁** | [HC-CV09](HC-CV09/README.md) |
| HC-CV10 | HC-CV09 晋级形状 | Winograd 完整阶段融合 | **DROP_BY_GATE，未触发** | [HC-CV10](HC-CV10/README.md) |
| HC-CV11 | 当前输入边界 | 预处理—首层卷积融合 | **DROP，历史真实融合 0.2083×** | [HC-CV11](HC-CV11/README.md) |
| HC-CV12 | HC-CV05 / HC-MAIN-R3 | 转换全包 DOTPROD oracle + 四卡 QAT | **KEEP**；同精度节省 0.998356 ms；COCO mAP50–95 仅降 0.002628 | [HC-CV12](HC-CV12/README.md) |
| HC-CV13 | HC-MAIN-R3 | aligned-8 结构化剪枝 | **DROP**；control/light/medium/targeted 四卡训练候选均未过精度门禁 | [HC-CV13](HC-CV13/README.md) |
| HC-CV14 | HC-CV00 + HC-CV12 | 42 组归因 + K2 leave-one-out | **KEEP**；最终图级节省 3.007641 ms，K2 排除 | [HC-CV14](HC-CV14/README.md) |
| HC-CV15 | HC-CV14 | 45 次 R1 正式视频 + 20 次 R2 定向复测 | **KEEP_DEPLOYMENT / DROP_ATTRIBUTION**；65 次、93,945 帧，审计通过 | [HC-CV15](HC-CV15/README.md) |

原始逐轮归档：`HC-CV02-07-evidence-v2.tar.gz`，SHA-256=`a79960d6aabd99fcb3344bf9de1be50e7f27bd84aa205a4139c54cf245f23c63`。

最终冻结主清单 SHA-256：`4f2420b4f83daf6fd93bbcb76f0841ee29a7efd7438fe79fd1bf9b3af620d0ce`。冻结审计为 PASS，核对 18 个主清单对象、R1 45 个视频哈希、R2 20 个视频哈希和三个可完整读取的归档。

本地跨文件复核见 [最终一致性审计 R2](最终一致性审计_R2.md)。

完整字段定义见 [实验登记模板](../HALO-Core_卷积优化实验登记模板.csv)。

## 2026-07-29：HC44 后 conv4 专项结论

- **当前可部署版本仍为 HC44**；HC52 不得替换线上/决赛候选。
- HC52 的 conv4 Winograd F(6x6,3x3) `T_N=92 + micro-pack12 + 保持分配拓扑` 在固定输入 100 次正式门禁中 9/9 获胜，相对父版本中位节省 `0.4782 ms`。
- 但 HC52 在 25,794 帧三场景视频门禁中仅整体推理均值节省 `0.267743 ms`（`1.010291x`）；Slovenska 仅 2/3 block 获胜且 P95 回退 `0.660267 ms`，因此严格判定 **DROP_VIDEO**。
- HC53 证明 conv4 局部计算本身仍稳定变快；尾延迟主要来自 OpenMP 团队生命周期/调度噪声向整网传播。`OMP_WAIT_POLICY=PASSIVE` 令绝对推理均值恶化约 `3.5–3.8 ms`，已排除。
- HC54 已完成：allocation/任务映射/正确性通过，但截尾均值、胜场和局部 P95门失败，严格 DROP。
- HC55A 的4/6线程均显著回退；HC55B未触发。HC56 direct packed-B 输入相位3/3变快但中位仅 `0.01491 ms`，低于 `0.08 ms`，严格 DROP。HC57因前置条件不成立未启动。

完整论证、工作集计算、正式门禁与 HC54–HC57 分级路线见 [HC-CV52/53 后卷积深度调研与下一轮执行计划](../HALO-Core_HC-CV52-53后卷积深度调研与下一轮执行计划.md)。

实际执行与最终关闭结论见 [HC-CV54–57 完整执行结果](../HALO-Core_HC-CV54-57完整执行结果.md)。

逐项完成性证明见 [HC-CV54–57 完成审计](HC-CV54-57完成审计.json)。
