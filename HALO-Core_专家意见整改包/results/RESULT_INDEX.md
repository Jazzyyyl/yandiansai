# 结果索引

| 目录/文件 | 状态 | 用途 |
|---|---|---|
| `formal_strict/` | PASS | 同原始图 PyTorch/ORT/stock NCNN/HALO runtime strict FP32 横评 |
| `formal_final_model_first_failed/` | FAIL | 最终模型首轮稳定性失败；完整保留，不参与主表 |
| `formal_final_model_confirm/` | PASS | A7 独立确认；最终检测级主表 |
| `final_default_accuracy/` | PASS | COCO val5000 默认部署精度、完整预测 gzip 和哈希 |
| `final_model_consistency/` | PASS | 最终模型 stock/flags00/flags10/flags11 fixed100 输出一致性 |
| `platform_final_model/` | PASS | 最终模型 `perf stat -r 5` 原始 CSV、输出、哈希与汇总 |
| `platform_secondary_branch/` | SECONDARY | 旧 `256b1502…` 分支 PMU，仅作历史机制证据 |
| `consistency_failures/` | FAIL/INVALID | 错误输出解释器、融合哨兵 stock 伪对照、packing 数值失败 |
| `audits/` | AUDIT | 初始 deployment phase 的具名作废说明 |
| `samples/` | PASS | 真实 COCO 输入/输出样例及预期正式 JSON |
| `PER_OPTIMIZATION_ATTRIBUTION.csv` | PASS | 28 行逐项贡献和最终记账边界 |

读取顺序：先看 `formal_strict/report.json` 的 `phases.strict`，再看 `formal_final_model_confirm/report.json`。初始 `formal_strict/report.json` 中旧 `deployment` 节已经被后续数值审计作废，不得引用；详见 `audits/initial_deployment_invalidation.json`。

