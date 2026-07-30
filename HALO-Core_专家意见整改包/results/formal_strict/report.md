# HC-REVIEW-R1 横向测速结果

结论：**PASS_TIMING_MATRIX**。

## strict

| arm | mean ms | p50 ms | p95 ms | restart CV |
|---|---:|---:|---:|---:|
| pytorch | 293.812446 | 293.769804 | 303.395386 | 0.355% |
| ort | 58.950985 | 58.320648 | 61.645055 | 0.539% |
| ncnn_stock_original | 98.152840 | 97.472100 | 101.347600 | 0.289% |
| halo_original | 98.167440 | 97.659500 | 101.516200 | 0.153% |

### 成对差值

| comparison | saving ms | speedup | reduction |
|---|---:|---:|---:|
| pytorch_to_ort | 234.861461 | 4.984012× | 79.936% |
| pytorch_to_ncnn_stock | 195.659606 | 2.993418× | 66.593% |
| ort_to_ncnn_stock | -39.201855 | 0.600604× | -66.499% |
| ncnn_stock_to_halo_runtime_on_original_graph | -0.014600 | 0.999851× | -0.015% |

## deployment

| arm | mean ms | p50 ms | p95 ms | restart CV |
|---|---:|---:|---:|---:|
| ncnn_original_prod | 39.546820 | 39.192400 | 41.960120 | 0.329% |
| halo_stock_p0 | 45.033080 | 44.675740 | 47.297820 | 0.363% |
| halo_stock_p1 | 33.907980 | 33.673660 | 35.694820 | 0.400% |
| halo_flags00 | 30.321940 | 30.071360 | 32.051080 | 0.396% |
| halo_flags10 | 29.982340 | 29.604340 | 32.149460 | 0.672% |
| halo_flags11 | 29.194520 | 28.832440 | 31.242000 | 0.609% |

### 成对差值

| comparison | saving ms | speedup | reduction |
|---|---:|---:|---:|
| packing_parameter_gain_on_halo_graph | 11.125100 | 1.328097× | 24.704% |
| stock_to_cumulative_runtime_flags_off | 3.586040 | 1.118266× | 10.576% |
| hc39_isolated_on_current_runtime | 0.339600 | 1.011327× | 1.120% |
| hc44_isolated_on_hc39_parent | 0.787820 | 1.026985× | 2.628% |
| stock_tuned_to_final_halo_runtime_same_graph | 4.713460 | 1.161450× | 13.901% |
| original_stock_prod_to_final_halo_composite | 10.352300 | 1.354597× | 26.177% |
