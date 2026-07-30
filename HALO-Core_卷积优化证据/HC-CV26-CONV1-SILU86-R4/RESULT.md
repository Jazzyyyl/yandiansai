# HC-CV26 `conv_1→silu_86` 精确融合执行结果

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-29
- Verification Status: VERIFIED NEGATIVE RESULT
- Version Label: HC-CV26-CONV1-SILU86-R4
- Parent: HC-CV24 `a0_b1_c1`
- Final Decision: `DROP_BELOW_THRESHOLD`

## 结论

本轮已经完整执行到预注册的 fixed-100 门禁。候选保持 `blob2` 和 `out0` 逐字节一致，也正确命中了唯一的 `conv_1` 融合分支；但真实净收益显著低于 `0.30 ms/frame` 门槛，稳定性和相对当前终版的净收益也未通过。因此不晋升 HC-CV26，当前最终路线仍为 HC-CV24 `a0_b1_c1`，三段完整视频按协议不运行。

## 正确性与实现审计

- 7 组常量输入 `-1/-0.25/-0/+0/0.01337/0.25/1`：P、C0、F1 的 `out0` 全部一致，C0/F1 的 `blob2` 全部一致。
- fixed100 `out0`：P/C0/F1 SHA-256 均为 `046a560cbd440e9b4526815c806aee7ad6c0be95b8eee9c3432d500580c76c45`。
- fixed100 `blob2`：C0/F1 SHA-256 均为 `870d7c484a2f0fdb1e77d2532653a315239fe36f7dc99a1768c6f943d63e9750`。
- profile/release 输出一致；单帧分支跟踪为 C0=0、F1=1；F1 图中 `silu_86` 调用数为 0。
- 反汇编确认 true specialization、126 条 lane-FMLA、4 条 FP16 `fdiv`、0 条多余 `dup`；仍观察到 2 次向量栈访问，作为寄存器压力证据保留。

## Profile 机制结果

| 项目 | C0 | F1 | F1−C0 |
|---|---:|---:|---:|
| `conv_1+silu_86` block | 2.838200 ms | 2.840300 ms | +0.002100 ms |
| profile network | 29.036900 ms | 29.052000 ms | +0.015100 ms |

融合确实删除了独立 `silu_86` 层，但精确 FP16 `exp/div` 计算仍然存在；只消除了中间张量遍历和一次层调度。首层卷积与原 SiLU 都只有 2 个 channel task，融合没有提高 8 核利用率，因此 6.25 MiB 理论读写削减没有转化成可申报的 block 加速。

## 9 轮 fixed100 结果

| 指标 | 结果 | 预注册门槛 | 判定 |
|---|---:|---:|---|
| C0−F1 配对中位节省 | 0.028500 ms | ≥0.300 ms | FAIL |
| C0−F1 20% 截尾均值节省 | 0.071371 ms | ≥0.300 ms | FAIL |
| C0−F1 普通均值节省 | 0.073767 ms | 诊断 | 仅约 0.27% |
| F1 胜场 | 6/9 | ≥8/9 | FAIL |
| C0 / F1 重启均值 CV | 2.1865% / 1.9610% | 均≤1.5% | FAIL |
| C0−F1 配对 p50 中位节省 | -0.039000 ms | 诊断 | 回退 |
| C0−F1 配对 p95 中位节省 | 0.026700 ms | ≥0 | PASS |
| C0 相对 P 中位回退 | -0.013300 ms | ≤0.100 ms | PASS |
| P−F1 配对中位节省 | -0.057700 ms | ≥0.200 ms | FAIL |
| P−F1 截尾均值节省 | -0.035100 ms | ≥0.200 ms | FAIL |

三路重启均值分别为 P=`27.459511 ms`、C0=`27.703478 ms`、F1=`27.629711 ms`。主指标的中位收益只有目标的 9.5%，且 F1 相对当前终版 P 的稳健指标为负，因此不能把单次或普通均值的微小正差申报为优化贡献。

## 环境与部署门禁

- 27/27 次进程前 quiet gate 通过；CPU0–7 busy 均不高于 20%，governor 始终为 `performance`，温度始终低于 75°C。
- 9/9 个 Latin 块有效，0 个作废；块内温差为 2–3°C，均不超过 5°C。
- fixed100 未通过，故三段完整视频按预注册规则明确标记为 `NOT_RUN_FIXED100_GATE`，不是遗漏。

## 工程尝试记录

| 尝试 | 结果 | 处理 |
|---|---|---|
| DEV-R1 | Python 3.8 不支持运行时求值的 `list[str]` | 保留失败现场；加入 future annotations |
| DEV-R2 | 正确性通过，但 GCC 9.3 把 lane intrinsic 展开成大量 `dup`，单轮 p50 回退 0.2273 ms | 保留反汇编；改用保持父版 lane-FMLA 的内联汇编 |
| DEV-R3 | 正确性再次通过，`dup=0`，单轮 p50 初筛改善 0.0233 ms | 冻结为正式候选，不按单轮继续调参 |
| Formal R1 | wrapper 预建 `graphs/` 与不可覆盖生成器冲突；无性能数据 | 原样保留，R2 只修目录顺序 |
| Formal R2 | 正确性/profile 均通过，但审计器把 spill 记录误设为未注册硬门槛；无 fixed100 数据 | 原样保留，R3 只对齐预注册判定 |
| Formal R3 | 第一块未提交前，awk 无换行导致 Bash `read` 在 `set -e` 下退出 | 未读取该块延迟值；R4 只补换行并先跑解析器回归测试 |
| Formal R4 | 27 个正式样本完整，`DROP_BELOW_THRESHOLD` | 权威结果 |

这些工程失败均未计入性能统计，也未改变候选源码或 KEEP 阈值。

## 复现与完整性

- 远端 `sha256sum.txt` 共 321 项，远端和本地副本均为 321/321 通过、0 缺失、0 mismatch。
- `HC-CV26-REPRO-AUDIT-R1` 从 base commit + HC-CV24 patch + HC-CV26 incremental patch 重建；两张图和三个正式执行器均逐字节复现。
- 正式证据位于 `remote_result/`，复现审计位于 `repro_audit/`，前三次正式执行尝试和三个开发态版本分别位于 `attempt_history/` 与 `development_history/`。

## 下一优化点

按原预注册后备路线，下一项应单独登记为 `HC-CV27-SILU86-SPATIAL`：保留未融合图和完全相同的精确 FP16 SiLU 数学，只把 `320×320×16` 空间域静态切分到至少 8 个任务，直接解决当前 `channels=2` 导致的 8 核利用不足。该路线机制不同，不能回填到 HC-CV26 的贡献中。
