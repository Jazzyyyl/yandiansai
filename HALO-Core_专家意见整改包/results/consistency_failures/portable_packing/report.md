# HC-REVIEW-R1 数值一致性报告

结论：**FAIL**。输入为 fixed100 的第 0 个真实预处理张量。

| 对比 | 字节完全一致 | max abs | mean abs | cosine |
|---|---:|---:|---:|---:|
| pytorch_vs_ort_original_graph_fp32 | false | 0.00357055664 | 3.13198391e-06 | 1.0000000000 |
| pytorch_vs_stock_ncnn_original_graph_fp32 | false | 0.00427246094 | 3.14064137e-06 | 1.0000000000 |
| ort_vs_stock_ncnn_original_graph_fp32 | false | 0.00526428223 | 3.07295607e-06 | 1.0000000000 |
| stock_vs_halo_runtime_original_graph_fp32 | true | 0 | 0 | 1.0000000000 |
| portable_stock_p0_vs_p1 | false | 7.125 | 0.160729314 | 0.9998998230 |
| portable_stock_vs_cumulative_runtime_flags_off | true | 0 | 0 | 1.0000000000 |
| portable_vs_fused_graph_on_same_runtime | true | 0 | 0 | 1.0000000000 |
| fused_graph_flags_off_vs_hc39 | true | 0 | 0 | 1.0000000000 |
| fused_graph_hc39_vs_hc39_hc44 | true | 0 | 0 | 1.0000000000 |
| unsupported_fused_graph_on_stock_vs_final | false | 9162.1875 | 106.193826 | 0.2909474136 |

- PyTorch 与 ONNX Runtime 的 5 次独立进程输出分别必须确定性复现。
- 跨框架转换只报告误差，不要求逐字节相等。
- 可移植父图/融合终图/HC39/HC44 的五条有效路线在 fixed100 上必须整流逐字节一致。
- fused_stock_unsupported 是负面对照，不进入任何速度收益计算。
