# ARM Optimized Routines Official Fast-Math Upgrade

## 目标

本轮将 ARM Optimized Routines 从“DFL decode 内部手写 AOR-like fast exp”升级为可链接官方 `libmathlib` 的 fast-math 后端，验证其是否适合全面升级 YOLO/NCNN 推理数学算子。

核心判断口径不是 “AOR 是否比 scalar `std::exp` 快”，而是：

- 是否比 NCNN ARM 路径现有 `neon_mathfun` 更快；
- 是否能进入真实 tail / tensor E2E；
- 是否能形成可解释、可开关、可回退的飞腾 AArch64 fast-math 后端。

## 已完成工程接入

| 模块 | 文件 | 状态 |
|---|---|---|
| AOR mathlib 构建 | `scripts/168_build_aor_math.sh` | 已完成，支持 GCC 9 无 SVE 头时自动转 AdvSIMD-only |
| AOR vs NCNN microbench | `src/ncnn/aor_ncnn_mathbench.cpp` | 已完成，覆盖 exp/sigmoid/swish/softmax/DFL |
| gate 报告 | `scripts/169_aor_ncnn_math_gate.sh` | 已完成，输出 json/csv/md |
| 官方 AOR tail backend | `src/ncnn/phytium_fast_math.h`, `src/ncnn/yolo_tail_decode.cpp` | 已接入 `PHYTIUM_DFL_EXP_BACKEND=aorlib` |
| CMake 链接 | `src/ncnn/CMakeLists.txt` | 已将 AOR libmathlib 链接到 bench 与 tail runners |

## AOR 构建结果

远端环境 GCC 9.3 缺少 `arm_sve.h`，AOR 26.01 默认会声明/编译 SVE 路径，因此构建脚本增加了可审计的环境适配：

- 缺少 `arm_sve.h` 时，仅 guard SVE API 声明；
- 过滤 `math/aarch64/sve` 与 `math/aarch64/experimental/sve` 源文件；
- 保留 `math/aarch64/advsimd`，即本轮真正使用的 AArch64 NEON/AdvSIMD fast-math。

构建产物：

- `/home/thtf/opt/phytium_accel/src/optimized-routines/build/lib/libmathlib.a`
- `/home/thtf/opt/phytium_accel/src/optimized-routines/build/lib/libmathlib.so`
- 已探测到 `_ZGVnN4v_expf` 与 `_ZGVnN4v_expf_1u` 符号。

## 官方 AOR vs NCNN neon_mathfun

正式 microbench 配置：`N=262144`，`ROWS=32768`，`SOFTMAX80_ROWS=8192`，`warmup=10`，`runs=80`。

关键结果来自：

- `results/json/aor_ncnn_mathbench_gate.json`
- `results/raw_csv/aor_ncnn_mathbench_gate.csv`
- `docs/report/aor_ncnn_mathbench_gate.md`

| 算子区域 | 对比对象 | 速度结论 | 工程决策 |
|---|---|---:|---|
| negative-domain exp | official AOR vs NCNN `exp_ps` | `1.7791x` | 进入 tail/DFL 候选 |
| softmax12 | official AOR vs NCNN softmax exp path | `1.2158x` | 进入 DFL/softmax 候选 |
| DFL12 expectation | official AOR vs NCNN exp path | `1.1838x` | 进入 DFL tail 候选 |
| Swish/SiLU | official AOR vs NCNN `sigmoid_ps` Swish | `0.7663x` | 不做 Swish 全局替换 |

结论：AOR official fast-math **不适合全面替换所有推理数学算子**。它适合接管 DFL/Softmax/negative-exp 这类 `exp(logit - max)` 热区；不适合替换 NCNN 当前 Swish/Sigmoid 路径，因为 NCNN `sigmoid_ps` 在该分布上更快。

## Tail E2E Smoke

使用 per-level RegMax12 detectcal clean、`img576`、`threads=8`、`packing=1`、`conf=0.001` 压力候选场景，比较：

- `PHYTIUM_DFL_EXP_BACKEND=exact`
- `PHYTIUM_DFL_EXP_BACKEND=aor`
- `PHYTIUM_DFL_EXP_BACKEND=aorlib`

| Backend | total mean ms | decode mean ms | postprocess mean ms | 说明 |
|---|---:|---:|---:|---|
| exact | `25.6953` | `0.676254` | `0.688222` | 基线 |
| inline aor | `25.8639` | `0.662548` | `0.674537` | decode 局部正收益，总时延受 inference 抖动影响 |
| official aorlib | `25.4876` | `0.665340` | `0.677372` | 已接入官方 AOR，decode 局部正收益 |

该 smoke 只证明 `aorlib` 后端可运行且局部 decode 正收益，不能作为最终 promotion 证据。下一步需要 repeat gate 与 COCO gate。

## Tail Consistency

同一配置下分别运行：

- `PHYTIUM_DFL_EXP_BACKEND=exact`
- `PHYTIUM_DFL_EXP_BACKEND=aorlib`

两者 out0 vs per-level tail consistency 摘要完全一致：

| Backend | baseline count | fast count | match ratio | equal-count image ratio | mean IoU | score MAE | class mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact | `1349` | `1356` | `1.000000` | `0.800000` | `0.968167` | `4.82e-05` | `0` |
| aorlib | `1349` | `1356` | `1.000000` | `0.800000` | `0.968167` | `4.82e-05` | `0` |

因此 `aorlib` 没有引入额外检测漂移；这里的 `0.968167` mean IoU 是 per-level tail 与 out0 解码路径本身的差异，不是 official AOR exp 的新增误差。

## 当前决策

1. `aorlib` 已进入 **tail/DFL fast-math 候选分支** 并完成正式 gate。
2. 暂不做 NCNN Swish/SiLU 全局替换，因为 official AOR Swish 比 NCNN `sigmoid_ps` 慢。
3. `aorlib` 的 COCO500 与 consistency 均安全，但 E2E 速度不足 1% promotion gate。
4. 当前结论：AOR official fast-math 保留为“DFL/Softmax 微内核创新与负结果边界”，不进入默认主路线。

## Formal Gate

新增完整 gate 入口：

- `scripts/170_aorlib_tail_e2e_gate.sh`
- `src/analysis/aorlib_tail_gate_report.py`

该 gate 同时比较 `exact / aor / aorlib` 三条 DFL exp backend，并输出 tensor/video/consistency/COCO 统一报告。

### Dense Candidate Gate, `conf=0.001`

报告：

- `docs/report/aorlib_tail_conf0p001_fullgate_gate.md`
- `results/json/aorlib_tail_conf0p001_fullgate_gate.json`

| Backend | Tensor total speedup | Tensor decode speedup | Video total speedup | Video decode speedup | COCO500 mAP50-95 | COCO gate |
|---|---:|---:|---:|---:|---:|---|
| exact | `1.0000x` | `1.0000x` | `1.0000x` | `1.0000x` | `0.388300` | baseline |
| aor | `1.0038x` | `1.0060x` | `1.0077x` | `1.0169x` | - | not run |
| aorlib | `0.9962x` | `0.9946x` | `1.0007x` | `1.0304x` | `0.388300` | PASS |

Consistency:

| Backend | Match ratio | Mean IoU | Score MAE | Class mismatch |
|---|---:|---:|---:|---:|
| exact | `1.000000` | `0.968167` | `4.82e-05` | `0` |
| aorlib | `1.000000` | `0.968167` | `4.82e-05` | `0` |

Decision：`HOLD_SPEED_GATE_FAILED`。`aorlib` 在 video decode/postprocess 有局部收益，但 tensor total 与 video total 均未稳定超过 1%。

### Normal Confidence Gate, `conf=0.25`

报告：

- `docs/report/aorlib_tail_conf0p25_gate_gate.md`
- `results/json/aorlib_tail_conf0p25_gate_gate.json`

| Backend | Tensor total speedup | Tensor decode speedup | Video total speedup | Video decode speedup |
|---|---:|---:|---:|---:|
| exact | `1.0000x` | `1.0000x` | `1.0000x` | `1.0000x` |
| aor | `1.0025x` | `1.0007x` | `1.0012x` | `0.9745x` |
| aorlib | `1.0031x` | `1.0039x` | `1.0039x` | `0.9901x` |

Decision：`HOLD_SPEED_GATE_FAILED`。常规阈值下 `aorlib` 只有约 `0.3%-0.4%` 总 E2E 级别波动收益，不足以进入默认主路线。

## 下一步

- 不继续把 AOR official math 扩展到 Swish/SiLU 默认路径。
- 保留 `PHYTIUM_DFL_EXP_BACKEND=aorlib` 作为可复现实验开关和报告中的底层创新证据。
- 后续若要继续挖 AOR，只建议做“更大 batch / 更密候选 / DFL+TopK 融合”场景，而不是全图数学替换。
- 当前主路线仍应优先放在模型结构、per-level tail、预处理内存布局与 NCNN 图级优化上。

