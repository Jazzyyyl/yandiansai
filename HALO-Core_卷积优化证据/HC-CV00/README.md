# HC-CV00：干净 RT7 父版本冻结

## Material Passport

- Origin Skill: `experiment-agent`
- Origin Mode: `run + validate`
- Origin Date: `2026-07-28`
- Verification Status: `VERIFIED`
- Version Label: `HC-CV00-v1`

## 结论

- Status: `PASS`
- Decision: `KEEP_BASELINE`
- 唯一变量：把历史 RT7 二进制对应的卷积补丁，从 NCNN commit `56775de50990ab7f16627efdcf5529b49541206f` 干净重建。
- 数值：默认与 FP32 均为 1,113,600 个输出逐元素完全一致，`max_abs_error=0`；检测语义完全一致。
- 稳定性：四组 CV 均不超过 1.10%，通过 1.5% 门禁。
- 复现带：clean/archived 的 paired median ratio，默认 `0.986629`、FP32 `1.011886`，均落在预设 ±2% 环境敏感复现带内。

## 计时结果

| 精度 | Archived mean | Clean mean | Clean-Archived | Archived CV | Clean CV |
|---|---:|---:|---:|---:|---:|
| default FP16 | 32.181029 ms | 32.624473 ms | +0.443444 ms | 0.7229% | 0.7269% |
| strict FP32 | 83.551956 ms | 82.954279 ms | -0.597677 ms | 0.2864% | 1.0976% |

这里的目的不是宣称 clean 更快或更慢，而是证明源码可重建、输出一致且时间落在环境复现带内。从 HC-CV01 起，所有候选都与 **clean RT7** 在同一轮 AB/BA/AB 中比较。

## 固定哈希

- 模型 param：`7903337287c8c114795149c42f133f8c0dd23c052bffa528e30059416f3cdafb`
- 模型 bin：`8983ec828b2dc3f633f0d98ea360728edc79b0afc22a61656d1a287afd8a65d4`
- 100 个输入 tensor：`6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a`
- RT7 卷积源码：`5fa3ae30060f040dec866a5df0e15f62edae3cdaec24c1b37d8757b18f202edc`
- 干净 runner：`c5ff3f42e4e29b3d1911dffe8e18f0fa0095ab47ebbbe6450e12212ca7ff9fef`

## 证据

- [完整报告](report.json)
- [构建与哈希清单](build_manifest.txt)
- [RT7 最小源码补丁](rt7_clean.patch)
- 原始逐轮 JSON 与 packed 输出保存在飞腾主机：`results/halo_conv/HC-CV00/raw/`
