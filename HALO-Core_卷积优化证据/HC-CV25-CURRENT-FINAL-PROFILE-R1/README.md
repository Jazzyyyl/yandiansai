# HC-CV25 当前终版推理耗时占比 R1

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-29
- Verification Status: VERIFIED
- Version Label: HC-CV25-R1

- Status: **PASS**
- Release control: `27.258033 ms`, CV `0.051%`
- Profile build network: `29.051800 ms`
- Layer sum / coverage: `26.371600 ms / 90.77%`
- Correctness byte-identical: `True`

## 算子组占比

| 类型 | 层数 | ms/frame | 占 profile 网络 | 占已解释层时间 |
|---|---:|---:|---:|---:|
| Convolution | 82 | 19.920367 | 68.57% | 75.54% |
| Swish | 71 | 2.978000 | 10.25% | 11.29% |
| Concat | 22 | 1.514533 | 5.21% | 5.74% |
| Slice | 10 | 0.620100 | 2.13% | 2.35% |
| ConvolutionDepthWise | 7 | 0.252367 | 0.87% | 0.96% |
| BinaryOp | 15 | 0.248367 | 0.85% | 0.94% |
| Softmax | 1 | 0.202967 | 0.70% | 0.77% |
| MatMul | 2 | 0.194800 | 0.67% | 0.74% |
| Flatten | 3 | 0.154433 | 0.53% | 0.59% |
| Interp | 2 | 0.104600 | 0.36% | 0.40% |
| Pooling | 3 | 0.103667 | 0.36% | 0.39% |
| Reshape | 3 | 0.052633 | 0.18% | 0.20% |
| Permute | 1 | 0.024700 | 0.09% | 0.09% |
| Split | 29 | 0.000067 | 0.00% | 0.00% |

## Top 20 层

| 排名 | 类型 | 层 | mean | profile 网络占比 |
|---:|---|---|---:|---:|
| 1 | Convolution | `conv_1` | 2.060900 ms | 7.09% |
| 2 | Convolution | `conv_2` | 1.413400 ms | 4.87% |
| 3 | Convolution | `conv_7` | 1.338900 ms | 4.61% |
| 4 | Convolution | `conv_6` | 0.999133 ms | 3.44% |
| 5 | Convolution | `conv_4` | 0.908767 ms | 3.13% |
| 6 | Convolution | `conv_44` | 0.863900 ms | 2.97% |
| 7 | Swish | `silu_86` | 0.781033 ms | 2.69% |
| 8 | Convolution | `conv_12` | 0.672933 ms | 2.32% |
| 9 | Convolution | `conv_63` | 0.615767 ms | 2.12% |
| 10 | Convolution | `conv_22` | 0.508767 ms | 1.75% |
| 11 | Convolution | `conv_40` | 0.479900 ms | 1.65% |
| 12 | Convolution | `conv_11` | 0.434133 ms | 1.49% |
| 13 | Convolution | `conv_5` | 0.397867 ms | 1.37% |
| 14 | Concat | `cat_0` | 0.365833 ms | 1.26% |
| 15 | Convolution | `conv_3` | 0.345233 ms | 1.19% |
| 16 | Convolution | `conv_47` | 0.331567 ms | 1.14% |
| 17 | Convolution | `conv_69` | 0.326867 ms | 1.13% |
| 18 | Convolution | `conv_53` | 0.326200 ms | 1.12% |
| 19 | Convolution | `conv_9` | 0.312567 ms | 1.08% |
| 20 | Convolution | `conv_70` | 0.308133 ms | 1.06% |

## 下一优化点

首选 `conv_1 → silu_86` 精确 store fusion。`silu_86` 当前独立耗时 `0.781033 ms`，是剩余最大的独立 Swish；HC-CV19 已证明相同精确机制可以兑现显式 Swish 预算。

四个高分辨率 Swish (`86/87/89/90`) 总诊断预算为 `1.380033 ms`；必须从 silu_86 单层开始，不能一次全开。

## 口径边界

- 无插桩 release control 才是绝对推理延迟。
- 本表占比来自独立 NCNN_BENCHMARK 构建，只用于定位和预算排序。
- 融合会把激活工作移入生产者卷积，因此不能用旧/新层时间简单相减冒充贡献。
