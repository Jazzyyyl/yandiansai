# HALO-Core 提交文件地图

| 路径 | 用途 | 是否为最终主张必需 |
|---|---|---|
| `README.md` | 飞腾环境、构建、转换、测速、准确率和预期输出入口 | 是 |
| `models/halo_packed_raw.torchscript` | 最终同源 TorchScript 导出物 | 是 |
| `models/halo_packed_raw.ncnn.param` | 最终 NCNN 图，SHA-256 以 `MANIFEST.sha256` 为准 | 是 |
| `models/halo_packed_raw.ncnn.bin` | 最终 NCNN 权重，SHA-256 以 `MANIFEST.sha256` 为准 | 是 |
| `patches/HC-CV44-CUMULATIVE-SOURCE-R1.patch` | 从固定 stock NCNN commit 构建累计 HALO 运行时的唯一补丁 | 是 |
| `patches/runtime.env` | HC39/HC44 最终开关及固定运行环境 | 是 |
| `deploy/phytium/halo_tail_benchmark.cpp` | 精确 HC-D1–D5 尾部、最终 D4 选择和检测级计时 runner | 是 |
| `src/halo_core/convert_ncnn.py` | TorchScript→PNNX/NCNN 转换、常量数值门禁和报告生成 | 是 |
| `src/halo_core/validate_ncnn_coco.py` | COCO val5000 准确率与预测文件生成 | 是 |
| `tools/` | NCNN 构建工具、fixed100 输出流、数值导出、统一 E2E runner 和历史微基准 | 是 |
| `optimization_ledger_R3.csv` | 原始完整 KEEP/DROP/FAIL/INVALID 实验台账 | 是 |
| `../protocols/` | 横评协议及 A1–A7 具名修正，均在相关正式计时前冻结 | 是 |
| `../scripts/` | 横评、最终矩阵、一致性、准确率、perf 和汇总脚本 | 是 |
| `../results/` | 原始 JSON/CSV/log、失败轮、确认轮、哈希和真实样例 | 是 |
| `../../HALO-Core_最终复现包/HC-FINAL-REPRO-R2.tar.gz` | 训练、导出、评测和历史实验的完整冻结归档 | 完整复现必需 |

`submission/` 不包含 SSH 密码、私钥、主机地址令牌、数据集授权文件或其他机器凭据。完整性检查统一运行：

```bash
sha256sum -c MANIFEST.sha256
```
