# HC-REVIEW-R1 最终模型统一测速结果

结论：**FAIL_FINAL_MODEL_MATRIX**。检测级总耗时与准确率均绑定到最终训练模型 790333…/e8357b…。

| arm | mean ms | p50 ms | p95 ms | restart CV |
|---|---:|---:|---:|---:|
| ncnn_original_total | 40.531340 | 40.120600 | 42.879440 | 0.511% |
| final_stock_total | 36.633199 | 36.372697 | 38.404024 | 0.125% |
| final_flags00_total | 34.723168 | 34.375979 | 37.108631 | 10.240% |
| final_flags10_total | 32.750894 | 32.383604 | 34.850735 | 0.982% |
| final_flags11_total | 31.833422 | 31.605329 | 33.530960 | 0.349% |

## 相邻收益拆分

| comparison | saving ms | speedup | reduction |
|---|---:|---:|---:|
| model_architecture_and_tail_composite | 3.898141 | 1.106410× | 9.618% |
| cumulative_runtime_same_final_model | 1.910031 | 1.055007× | 5.214% |
| hc39_isolated_same_final_model | 1.972274 | 1.060220× | 5.680% |
| hc44_isolated_on_hc39_parent | 0.917472 | 1.028821× | 2.801% |
| total_self_runtime_same_final_model | 4.799777 | 1.150778× | 13.102% |
| original_to_final_composite_endpoint | 8.697918 | 1.273232× | 21.460% |

默认部署精度 mAP50-95：0.38925096039651835；严格 FP32 参考：0.38960724873740676。

packing=0→1 未通过 A4 数值门槛，不计入优化贡献。
