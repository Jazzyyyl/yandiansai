# HC-REVIEW-R1 最终模型统一测速结果

结论：**PASS_FINAL_MODEL_MATRIX**。检测级总耗时与准确率均绑定到最终训练模型 790333…/e8357b…。

| arm | mean ms | p50 ms | p95 ms | restart CV |
|---|---:|---:|---:|---:|
| ncnn_original_total | 40.479020 | 40.016860 | 42.909460 | 0.649% |
| final_stock_total | 36.939331 | 36.542918 | 39.042833 | 0.810% |
| final_flags00_total | 32.931415 | 32.471191 | 35.835474 | 1.210% |
| final_flags10_total | 32.528494 | 32.251735 | 34.641123 | 0.176% |
| final_flags11_total | 31.699122 | 31.380756 | 33.877224 | 0.290% |

## 相邻收益拆分

| comparison | saving ms | speedup | reduction |
|---|---:|---:|---:|
| model_architecture_and_tail_composite | 3.539689 | 1.095824× | 8.745% |
| cumulative_runtime_same_final_model | 4.007916 | 1.121705× | 10.850% |
| hc39_isolated_same_final_model | 0.402921 | 1.012387× | 1.224% |
| hc44_isolated_on_hc39_parent | 0.829372 | 1.026164× | 2.550% |
| total_self_runtime_same_final_model | 5.240209 | 1.165311× | 14.186% |
| original_to_final_composite_endpoint | 8.779898 | 1.276976× | 21.690% |

默认部署精度 mAP50-95：0.38925096039651835；严格 FP32 参考：0.38960724873740676。

packing=0→1 未通过 A4 数值门槛，不计入优化贡献。
