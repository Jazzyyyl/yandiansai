# HC-CV16 当前最终路线重剖析 R1

- 状态：**PASS**
- 无插桩 release control：`28.793900 ms`，CV `0.315%`
- 独立 NCNN_BENCHMARK 网络均值：`30.632500 ms`
- per-layer 解释率：`91.07%`
- 当前图 INT8 层数：`3`

## Layer Group

| 类型 | 层数 | ms/frame | profile 网络占比 |
|---|---:|---:|---:|
| Convolution | 82 | 20.449700 | 66.76% |
| Swish | 77 | 3.515500 | 11.48% |
| Concat | 23 | 2.022533 | 6.60% |
| Slice | 10 | 0.647567 | 2.11% |
| BinaryOp | 15 | 0.242800 | 0.79% |
| ConvolutionDepthWise | 7 | 0.239700 | 0.78% |
| Softmax | 1 | 0.201767 | 0.66% |
| MatMul | 2 | 0.196100 | 0.64% |
| Flatten | 3 | 0.154200 | 0.50% |
| Pooling | 3 | 0.093967 | 0.31% |
| Interp | 2 | 0.063467 | 0.21% |
| Reshape | 3 | 0.050567 | 0.17% |
| Permute | 1 | 0.020300 | 0.07% |
| Split | 29 | 0.000000 | 0.00% |

## Top Layers

| 排名 | 类型 | 层名 | mean ms | p95 ms | calls |
|---:|---|---|---:|---:|---:|
| 1 | Convolution | `conv_1` | 2.253700 | 2.532000 | 300 |
| 2 | Convolution | `conv_2` | 1.418567 | 1.580500 | 300 |
| 3 | Convolution | `conv_7` | 1.201000 | 1.482500 | 300 |
| 4 | Convolution | `conv_6` | 0.984967 | 1.161000 | 300 |
| 5 | Convolution | `conv_4` | 0.929967 | 1.020000 | 300 |
| 6 | Convolution | `conv_44` | 0.911433 | 1.010500 | 300 |
| 7 | Swish | `silu_86` | 0.783067 | 0.790500 | 300 |
| 8 | Convolution | `conv_12` | 0.723967 | 0.780500 | 300 |
| 9 | Convolution | `conv_63` | 0.670333 | 0.710000 | 300 |
| 10 | Convolution | `conv_22` | 0.516700 | 0.550000 | 300 |
| 11 | Convolution | `conv_40` | 0.515400 | 0.550000 | 300 |
| 12 | Convolution | `conv_11` | 0.483167 | 0.520500 | 300 |
| 13 | Convolution | `conv_5` | 0.430833 | 0.430500 | 300 |
| 14 | Concat | `cat_0` | 0.401033 | 0.440500 | 300 |
| 15 | Concat | `cat_10` | 0.397233 | 0.450000 | 300 |
| 16 | Convolution | `conv_47` | 0.392733 | 0.430000 | 300 |
| 17 | Convolution | `conv_9` | 0.387433 | 0.420000 | 300 |
| 18 | Convolution | `conv_53` | 0.328333 | 0.350000 | 300 |
| 19 | Convolution | `conv_69` | 0.316300 | 0.380000 | 300 |
| 20 | Convolution | `conv_68` | 0.306967 | 0.370000 | 300 |
| 21 | Convolution | `conv_3` | 0.302333 | 0.360000 | 300 |
| 22 | Convolution | `conv_70` | 0.294533 | 0.320000 | 300 |
| 23 | Convolution | `conv_64` | 0.281000 | 0.290500 | 300 |
| 24 | Concat | `cat_22` | 0.263933 | 0.290000 | 300 |
| 25 | Convolution | `conv_50` | 0.261600 | 0.290000 | 300 |

## INT8 Boundary Budget

- input quantize：`0.294772 ms/frame`
- output dequantize：`0.178197 ms/frame`
- INT8 core：`1.549324 ms/frame`
- accumulator/output allocation：`0.003437 ms/frame`
- 三个 INT8 层后的独立 Swish：`0.189133 ms/frame`
- quant + dequant + separate Swish 可攻击预算：`0.662102 ms/frame`

## Direct Concat → Convolution

| Concat | Concat ms | 输入段 | Consumer | Consumer ms | INT8 scale term |
|---|---:|---:|---|---:|---:|
| `cat_0` | 0.401033 | 3 | `conv_6` | 0.984967 | 0 |
| `cat_10` | 0.397233 | 2 | `conv_44` | 0.911433 | 2 |
| `cat_8` | 0.146600 | 2 | `conv_40` | 0.515400 | 0 |
| `cat_1` | 0.118067 | 3 | `conv_11` | 0.483167 | 2 |
| `cat_11` | 0.116700 | 3 | `conv_47` | 0.392733 | 0 |
| `cat_12` | 0.073600 | 2 | `conv_49` | 0.248367 | 0 |
| `cat_3` | 0.058333 | 3 | `conv_21` | 0.248267 | 0 |
| `cat_13` | 0.040233 | 3 | `conv_52` | 0.202433 | 0 |
| `cat_9` | 0.031900 | 3 | `conv_43` | 0.217833 | 0 |
| `cat_5` | 0.024667 | 3 | `conv_31` | 0.174600 | 0 |
| `cat_14` | 0.021800 | 2 | `conv_54` | 0.167867 | 0 |
| `cat_6` | 0.020233 | 4 | `conv_33` | 0.210633 | 0 |
| `cat_16` | 0.019800 | 3 | `conv_62` | 0.161933 | 0 |
| `cat_7` | 0.011667 | 2 | `conv_39` | 0.106400 | 0 |
| `cat_2` | 0.011533 | 2 | `conv_20` | 0.041867 | 0 |
| `cat_4` | 0.010000 | 2 | `conv_30` | 0.036500 | 0 |
| `cat_15` | 0.010000 | 2 | `conv_61` | 0.036433 | 0 |

## 解释边界

- Layer group 来自只开启 `NCNN_BENCHMARK` 的独立构建。
- INT8/branch/source rows 来自另一个只开启源码计时的构建，属于嵌套诊断，不能与 layer group 重复相加。
- 正式速度只引用无插桩 release control；profile build 的网络均值不作为加速结论。
