# HC-CV24 最终增量复现包 R1

本包冻结本轮最终路线 `a0_b1_c1`：保留 HC-CV19 的 6 个精确 FP16 SiLU 卷积尾声（B），保留 HC-CV18-A 的 `cat_10 → conv_44` 分段量化（C），剔除全因子复验中对 B+C 组合产生 `-0.096580 ms` 条件贡献的 HC-CV18（A）。HC-CV17 仅作为上游 NCNN 底座，不计为自研贡献。

## 权威结果

- 固定 100 个真实输入、同一二进制、5 次循环重启：`28.718060 → 27.396520 ms`，节省 `1.321540 ms`，输出逐字节一致。
- 3 个完整公开视频、父版/终版各 3 次配对重启，共 25,794 帧：加权推理 `29.797706 → 28.568603 ms`，节省 `1.229103 ms`，推理加速 `1.043023×`。
- 完整管线加权均值 `51.866556 → 50.632394 ms`，加速 `1.024375×`；完整管线加权 p95 `64.507325 → 63.101148 ms`。
- 每场景推理均为 `3/3` 胜出，全部重启 CV ≤ 2%，代表视频解码后逐帧一致，100 个真实张量的完整输出流 SHA-256 相同。

## 文件说明

- `halo_core_hc_cv24_parent.ncnn.param`：正式视频父版参数，SHA-256 为 `eadca546...77104`。
- `halo_core_hc_cv24_final.ncnn.param/.bin`：最终图与权重。
- `HC-CV24-RUNTIME-SOURCE-R1.patch`：相对 `BASE_COMMIT.txt` 所列 NCNN commit 的完整运行时增量。
- `HC-CV24-SUMMARY-R1.json`、`HC-CV24-EFFECTS-R1.csv`：2³ 全因子原始汇总和效应分解。
- `HC-CV24-FORMAL-VIDEO-R1.json/.csv`：完整视频正式门禁。
- `HC-CV24-BATCH-CORRECTNESS-R1.json`：100 个真实张量的输出流一致性证明。
- `HC-CV24-REPRO-AUDIT-R1.json`：干净 commit 重建、补丁同一性、输出摘要和测速复核。
- `audit_hc_cv24_local.py`：对本地证据目录、账本、最终图结构、代表视频和本包哈希做独立一致性审计。
- `representative_videos/`：每个场景父版/终版第 1 次完整输出，共 6 个视频。
- `sha256sum.txt`：本包所有冻结文件的 SHA-256 清单。

## 在飞腾主机复现

准备一个干净、可写且位于 `56775de...` 的 NCNN worktree，以及固定输入 `ncnn_video_input_tensors.bin`。输入文件必须先与 `INPUTS.sha256` 相符；它可复用既有正式输入缓存，也可按原视频预处理协议重新生成，但不能用不同输入替代后再比较延迟。

```bash
export NCNN_SRC=/absolute/path/to/clean/ncnn
export INPUTS=/absolute/path/to/ncnn_video_input_tensors.bin
export OUT_DIR=/absolute/path/to/new/output_dir
bash reproduce_hc_cv24.sh
```

脚本会核对 commit、应用冻结补丁、重新编译、分别测速父版/终版，并验证最终 100 张量输出流摘要。`OUT_DIR` 必须不存在，以免旧结果混入。

## 口径边界

本轮速度结论只与同硬件、同精度图、同 640 输入、8 线程绑核 `0-7`、相同预处理/后处理的父版比较。历史 `94.054 ms` 属于严格 FP32 模型与尾部的旧口径，不与本轮数字直接相减，也不作为决赛优化贡献。
