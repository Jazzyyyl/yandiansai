# HC-CV10：Winograd 完整阶段融合门禁

## Material Passport

- Experiment ID: `HC-CV10`
- Required parent: `HC-CV09` 的晋级形状
- Intended only change: 在 CV09 胜者上减少 Winograd 中间张量，并合并输出变换与后处理
- Verification status: `NOT_TRIGGERED / DROP_BY_GATE`
- Decision date: `2026-07-28`

## 结论

**不触发实现，按门禁关闭。** HC-CV09 的 11 个完整卷积分支没有任何形状达到 `≥1.15× + 5/5 获胜 + 正确性通过`，因此不存在合法的 CV09 胜者可作为 HC-CV10 父版本。计划要求 HC-CV10 相对 CV09 再节省 `≥0.10 ms`；在父候选为空时继续写融合代码，会同时违反单变量归因和停止规则。

这不是“没有尝试过 Winograd”，而是避免重复本项目已经冻结的 `TILE_N`/局部阶段路线。当前新实验 HC-CV09 已把输入变换、GEMM、输出变换、偏置和写回完整计入；旧路线中局部阶段微测可出现 `1.4×–2.45×`，但整网只能达到约 `0.9953×–1.0163×`，说明局部数字不能外推为网络收益。

## 当前门禁链

| 门禁 | 要求 | 结果 |
|---|---:|---:|
| HC-CV09 至少一个完整分支晋级 | ≥1.15×、5/5、正确性 PASS | 0 个形状 |
| HC-CV09 预测网络节省 | ≥0.25 ms | 0.000000 ms |
| HC-CV10 合法父候选 | 至少 1 个 | 0 个 |
| HC-CV10 决策 | 相对 CV09 再省 ≥0.10 ms | NOT TRIGGERED |

## 冻结的同项目历史证据

这些数据来自同一飞腾 D3000 项目的旧 YOLO11n/NCNN 分支，只用于证明“不可原样重复”的路线边界，不作为当前 HC-CV05 的新增贡献：

| 旧路线 | 基线 → 候选 | 倍率 | 输出 | 结论 |
|---|---:|---:|---|---|
| Winograd blocked | 35.9505 → 35.7217 ms | 1.006405× | exact | 正向但低于旧门槛 |
| input + N100 | 36.1216 → 35.7063 ms | 1.011631× | exact | 正向但低于旧门槛 |
| output pack8 inner | 35.9978 → 36.1696 ms | 0.995250× | exact | 回退 |
| input/output + N100 | 36.1283 → 35.5715 ms | 1.015653× | exact | 正向但低于旧门槛 |
| input/output + N88（tensor） | 36.2638 → 35.6807 ms | 1.016342× | exact | 未通过严格稳定门槛 |
| N88（单视频） | inference 37.8077 → 37.1116 ms；total 48.4973 → 47.7550 ms | 1.018757× / 1.015544× | tensor exact | 仅通过当时放宽门槛 |

历史阶段微基准中，blocked-local-pack 在 5 个形状里有 3 个达到 `1.4165×–2.4535×`，另外 2 个却只有 `0.6395×/0.7775×`；整网兑现远低于局部数字。新一轮 HC-CV09 完整分支结果进一步确认该机制没有达到重新开启的条件。

## 证据

- 当前父门禁：[HC-CV09](../HC-CV09/README.md)
- 历史 JSON 位于 `historical/`，全部从远端 `results/json/` 原样下载
- 关键 SHA-256：
  - `ncnn_winograd_blocked_gate.json`: `4daaeff8e1789d36c8d4f47f8eec1168a1d314d1a88517075cc872e51b771786`
  - `ncnn_winograd_combo_n100_top1_gate.json`: `dbcbcb905aa3bf51f4ea9eea7735e96a2972b532a7b7e829b2731b4aeeaa741b`
  - `ncnn_winograd_output_pack8_inner_gate.json`: `0b5e1ca381c22eb81579e7dc2ec9ff8c329dfbeb9171e64a000b1ce94207079f`
  - `ncnn_winograd_output_combo_n100_gate.json`: `a59977c67370bf88e5edcfba01aa0d6e19c7555418faa86055010ca2f2e3de4b`
  - `ncnn_winograd_gemm_n88_top1_output_gate.json`: `c9c022d32b47e3f0feb5993299b51818371f559cd4bc058ca1e118dc5803b9a4`
  - `ncnn_winograd_n88_video_gate.json`: `b2411361d028676d424865655bc24f0b1c02c53aa2109f1d1ff72f26f08c6942`
  - `ncnn_winograd_input_fusion_microbench.json`: `f35e5d186f80c42f156413136fec16cfc190abbe4255b56d7021e1ebd4bf7dba`
  - `winograd_e2e_gap_analysis.json`: `38305fa5c3eb83e81d457ab70f075426744736e1c318736a701a3a97cc9ad40e`

最终状态为 `DROP_BY_GATE`，不会进入 HC-CV14 组合，也不会申报贡献。
