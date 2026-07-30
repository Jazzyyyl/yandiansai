# HC-CV26 完整性审计

审计对象：`HC-CV26-CONV1-SILU86-R4` 及其独立复现轮 `HC-CV26-REPRO-AUDIT-R1`。

| 阶段 | 状态 | 审计结论 |
|---|---|---|
| A. 父版本与单变量冻结 | PASS | 父版本为 HC-CV24 `a0_b1_c1`；唯一算法变化为 `conv_1` 最终 FP16 量化值上的精确 SiLU 尾声，并仅删除 `silu_86`。 |
| B. 开发门禁 | PASS | DEV-R3 达到输出逐字节一致、候选分支命中和反汇编 `dup=0`；之后冻结实现进入正式轮。 |
| C. 正确性 | PASS | 7 种填充值的 P/C0/F1 out0 一致；C0/F1 blob2 一致；fixed100 out0 SHA-256 全部为 `046a560cbd440e9b4526815c806aee7ad6c0be95b8eee9c3432d500580c76c45`。 |
| D. 机制与 profile | PASS | C0 的 `conv_1+silu_86=2.8382 ms`，F1 的融合 `conv_1=2.8403 ms`，差值 `+0.0021 ms`；候选分支仅在 F1 命中。 |
| E. fixed100 正式门禁 | PASS_EXECUTION / DROP_DECISION | 27/27 原始 JSON、27/27 quiet gate、9/9 有效区块；均值节省 `0.073767 ms`，中位/截尾节省 `0.028500/0.071371 ms`，6/9。未达到预注册 KEEP 门。 |
| F. 完整视频 | NOT_RUN_BY_GATE | fixed100 失败后按预注册规则禁止启动；`video/NOT_RUN_FIXED100_GATE.txt` 留存了门禁证据。 |
| G. 复现与归档 | PASS | 干净重建的 C0/F1 图、bench/dump/batch 二进制逐字节一致；本地对 R4 清单校验 321/321，0 缺失、0 不匹配。R1–R3 与 DEV-R1–R3 均独立归档。 |

最终判定：`DROP_BELOW_THRESHOLD`。该候选证明了精确融合可行，但没有证明可复现、达到门槛的速度收益，因此不得合入当前最终路线；HC-CV24 `a0_b1_c1` 保持不变。
