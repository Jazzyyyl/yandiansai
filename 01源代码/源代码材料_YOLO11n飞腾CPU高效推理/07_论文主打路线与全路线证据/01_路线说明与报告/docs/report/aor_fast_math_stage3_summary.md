# Stage 3 AOR Fast-Math DFL Decode Summary

Updated: 2026-06-17 01:20

## Goal

本阶段验证 ARM Optimized Routines 风格的 AdvSIMD fast-math 是否适合进入 YOLO DFL decode / sigmoid / softmax 热区，目标是形成“面向 YOLO DFL 分布回归的飞腾 AArch64 fast-math decode kernel”。

## Implementation

新增和修改：

- `src/ncnn/phytium_fast_math.h`
  - AOR-derived AdvSIMD `expf` negative-domain kernel：面向 `exp(logit - max)`，输入区间固定为 `[-10, 0]`。
  - bit-level fast exp 对照。
  - rank sigmoid、poly5 sigmoid、AOR sigmoid batch 对照。
- `src/ncnn/yolo_tail_decode.cpp`
  - 新增 `PHYTIUM_DFL_EXP_BACKEND=exact|bit|aor`。
  - 新增 `PHYTIUM_SCORE_SIGMOID_BACKEND=exact|rank|poly5|aor`。
  - tail301 与 per-level tail 共享同一套 DFL exp backend。
- `src/ncnn/phytium_mathlib_microbench.cpp`
  - 扩展 batch exp / sigmoid / DFL expectation microbench。
- `scripts/165_aor_fast_math_gate.sh`
  - 一键运行 microbench、DecodeAware9、RegMax10、per-level RegMax12 的 tensor/video E2E gate。
- `src/analysis/aor_fast_math_gate_report.py`
  - 汇总 exact vs AOR 的 E2E gate。

## Microbench Result

Source:

- `results/json/aor_fast_math_microbench.json`
- `docs/report/aor_fast_math_microbench.md`

| Benchmark | Baseline | Candidate | Speedup | Max abs error |
|---|---:|---:|---:|---:|
| bit fast exp, negative domain | 1.631588 ms | 0.121455 ms | 13.4337x | 0.043037 |
| AOR AdvSIMD exp, negative domain | 1.631588 ms | 0.347163 ms | 4.6998x | 0.000000 |
| poly5 sigmoid | 1.978678 ms | 0.266326 ms | 7.4295x | 0.076636 |
| AOR sigmoid | 1.978678 ms | 0.965370 ms | 2.0497x | 0.000000 |
| DFL expectation + AOR exp | 3.545330 ms | 1.754899 ms | 2.0202x | 0.000003 |

结论：AOR fast-math 在纯数学热区通过 microbench gate，尤其是 DFL expectation 的精确 fast exp 达到 `2.0202x`，误差可以忽略。

## E2E Gate Result

Source:

- `results/json/aor_fast_math_decode_gate.json`
- `docs/report/aor_fast_math_decode_gate.md`

| Route | Exact total | AOR total | Total speedup | Exact decode | AOR decode | Decode speedup | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| DecodeAware9 tensor | 26.115 ms | 25.968 ms | 1.0057x | 0.940 ms | 0.955 ms | 0.9845x | HOLD |
| DecodeAware9 video | 36.297 ms | 36.547 ms | 0.9931x | 0.920 ms | 0.763 ms | 1.2067x | HOLD |
| RegMax10 tensor | 25.746 ms | 25.814 ms | 0.9974x | 1.177 ms | 1.164 ms | 1.0108x | HOLD |
| RegMax10 video | 36.123 ms | 36.276 ms | 0.9958x | 0.924 ms | 0.973 ms | 0.9498x | HOLD |
| Per-level RegMax12 tensor | 25.245 ms | 25.070 ms | 1.0070x | 0.568 ms | 0.567 ms | 1.0011x | HOLD |
| Per-level RegMax12 video | 35.815 ms | 35.685 ms | 1.0037x | 0.551 ms | 0.541 ms | 1.0183x | HOLD |

当前验收结论：

- Batch exp / sigmoid microbench：PASS。
- DFL/tail E2E >= 1%：HOLD。
- COCO subset mAP：暂不触发，因为 E2E 速度门槛尚未通过。

## Why Microbench Does Not Convert To E2E

1. DFL decode 在当前稀疏候选路径里占比很小，通常只有 `0.55-1.18 ms`，而完整 tensor/video E2E 主要由 NCNN inference、视频读写、预处理和 NMS 决定。
2. AOR exp 本身更精确，但比 bit-fast exp 更重；在小批量、分散的 DFL 调用中，函数切换和内存访问成本会吃掉部分数学收益。
3. 当前 decoder 已经先做 class gate，只有通过置信度阈值的候选才进入 DFL，所以 DFL 不是全量 anchor 热区。
4. 近似 bit exp 虽然 microbench 更快，但已有 `fast_dfl_exp_experiment.md` 证明 E2E 没有稳定收益，并且框 IoU 有可见漂移，不能直接推广。

## Decision

AOR fast-math 不进入当前默认主线，但保留为核心创新候选的底层模块。

它的价值在于：

- 形成了可切换、可复现的 AArch64 fast-math DFL backend。
- 证明精确 AdvSIMD exp 在数学热区可获得 `4.6998x` batch exp 和 `2.0202x` DFL expectation microbench 收益。
- 给后续“候选压缩 + 批量 DFL buffer + native tail fusion”提供了可靠数学内核。

下一步不应继续只替换 exp，而应把 DFL 计算重构成更大的批量：

1. 在 tail decoder 中先收集通过 class gate 的候选，形成 contiguous DFL logits buffer。
2. 对 buffer 批量运行 AOR exp + softmax + expectation。
3. 将 DFL expectation、box decode、score sigmoid 合并成一个 batch tail kernel。
4. 只在该 batch kernel 上重新跑 COCO subset mAP 和 video E2E。

只有当 batch tail kernel 带来 `>=1%` E2E 正收益后，再触发 COCO500/COCO1000 mAP gate。


## Batch Candidate DFL Follow-up

Source:

- `results/json/aor_batch_dfl_gate.json`
- `results/json/aor_batch_conf005_dfl_gate.json`
- `results/json/aor_batch_conf0001_dfl_gate.json`
- `docs/report/aor_batch_dfl_gate.md`
- `docs/report/aor_batch_conf005_dfl_gate.md`
- `docs/report/aor_batch_conf0001_dfl_gate.md`

在只替换 exp/sigmoid 后，继续实现了候选框 4-lane batch DFL gather kernel：

- `PHYTIUM_ENABLE_CANDIDATE_COMPACT_DFL=1`：只对通过 class gate 的候选做 DFL decode。
- `PHYTIUM_ENABLE_CANDIDATE_BATCH_DFL=1`：对候选框按 4 个 anchor 一组进行 NEON gather + AOR/精确 exp softmax expectation。
- `PHYTIUM_DFL_EXP_BACKEND=exact|aor`：同一条 batch DFL kernel 可切换精确 exp 与 AOR AdvSIMD exp。

### Default threshold, conf=0.25

| Route | Scenario | Batch AOR vs compact exact | Batch AOR vs batch exact | Decode speedup | Gate |
|---|---|---:|---:|---:|---|
| DecodeAware9 | tensor | 1.0015x | 0.9976x | 1.0597x | HOLD |
| DecodeAware9 | video | 1.0074x | 1.0047x | 0.9967x | HOLD |
| RegMax10 | tensor | 1.0044x | 1.0002x | 1.0077x | HOLD |
| RegMax10 | video | 0.9993x | 1.0133x | 0.9529x | HOLD |
| Per-level RegMax12 | tensor | 1.0082x | 1.0027x | 1.0054x | HOLD |
| Per-level RegMax12 | video | 0.9864x | 0.9863x | 0.9774x | HOLD |

默认阈值下，batch DFL 接近但没有达到 `>=1%` E2E gate。最好的 tensor 收益是 per-level RegMax12 的 `1.0082x`，仍低于进入主线门槛。

### Low threshold stress, conf=0.05

| Route | Batch AOR vs compact exact | Batch AOR vs batch exact | Decode speedup | Gate |
|---|---:|---:|---:|---|
| DecodeAware9 | 1.0031x | 0.9943x | 0.8661x | HOLD |
| RegMax10 | 0.9969x | 0.9979x | 1.0109x | HOLD |
| Per-level RegMax12 | 0.9994x | 1.0009x | 1.0193x | HOLD |

`conf=0.05` 增加候选框数量后，decode 层有局部收益，但总 E2E 仍未稳定转正。

### Extreme candidate-density stress, conf=0.001

| Route | Batch AOR vs compact exact | Batch AOR vs batch exact | Decode speedup | Gate |
|---|---:|---:|---:|---|
| DecodeAware9 | 0.9883x | 0.9910x | 0.9883x | HOLD |
| RegMax10 | 1.0174x | 0.9990x | 1.0292x | PASS |
| Per-level RegMax12 | 1.0154x | 1.0027x | 1.0329x | PASS |

在 `conf=0.001` 的极密候选框压力模式下，batch DFL 首次把 microbench 收益转化为 tensor E2E 收益：

- RegMax10：总 E2E `1.0174x`，decode `1.0292x`。
- Per-level RegMax12：总 E2E `1.0154x`，decode `1.0329x`。

这说明 batch DFL kernel 本身是有效的，但它的收益依赖候选框密度。当常规阈值下 DFL decode 只占 `~0.5-1.2 ms` 时，总流水线很难超过 1% gate；当候选框极密、decode 负载变重时，batch gather + AOR fast-math 可以显著减少后处理成本。


### Tail-to-tail consistency under conf=0.001

Source:

- `results/json/aor_batch_conf0001_regmax10_train_like_compact_vs_batch_aor_tail_consistency.json`
- `results/json/aor_batch_conf0001_perlevel_all12_clean_compact_vs_batch_aor_tail_consistency.json`

为了确认 batch DFL 的收益不是由输出漂移或 NMS 偶然变化造成，额外做了 compact exact tail 与 batch AOR tail 的直接预测对比：

| Route | Baseline / fast predictions | Equal-count image ratio | Mean / max count delta | Mean / min IoU | Score MAE | Class mismatch |
|---|---:|---:|---:|---:|---:|---:|
| RegMax10 | 5317 / 5317 | 0.9800 | 0.02 / 1 | 0.998824 / 0.000000 | 0.000000052 | 0 |
| Per-level RegMax12 | 1356 / 1356 | 1.0000 | 0 / 0 | 0.998181 / 0.972357 | 0.000000006 | 0 |

结论：

- Per-level RegMax12 的 compact exact 与 batch AOR tail 在 100 帧压力输入上完全等数量，最差匹配 IoU 仍为 `0.972357`，可视为数值一致。
- RegMax10 的均值 IoU 和分数误差也接近一致，但存在极少量边界/NMS 排序差异，最多 1 个框数量差异；因此 RegMax10 只作为候选，不优先于 per-level RegMax12。
- 这一步证明 `conf=0.001` 下的 tensor E2E 收益不是通过牺牲类别或大幅框偏移换来的。

## Updated Decision

AOR fast-math + candidate batch DFL 仍不作为默认交付路线，但可以作为“深度创新模块”保留并进入报告：

- 默认推理阈值 `conf=0.25`：不进入主线，因为 E2E gate 未达标。
- 密集候选/低阈值/高召回模式：作为可选优化开关，RegMax10 与 per-level RegMax12 已在 `conf=0.001` tensor gate 达到 `1.5%-1.7%` 总收益。
- 技术创新表述：面向 YOLO DFL 分布回归的飞腾 AArch64 fast-math + candidate-batched tail decode kernel，能够在候选密集场景将数学热区收益转化为端到端收益。

后续如果要继续推进该方向，优先做两件事：

1. 把 batch DFL 与 NMS 前 top-k/filter 融合，让常规 `conf=0.25` 也能形成足够大的连续 batch，同时减少 scatter/gather 开销。
2. 在 `conf=0.001` 通过 box 一致性和 COCO subset mAP gate 后，把它定义为“高召回候选模式”的可选后端，而不是替换默认后端。


## Top-K Fusion Follow-up

Source:

- `scripts/167_aor_topk_fusion_gate.sh`
- `src/analysis/aor_topk_fusion_report.py`
- `results/json/aor_topk_fusion_conf0p25_gate.json`
- `results/json/aor_topk_fusion_conf0p001_gate.json`
- `docs/report/aor_topk_fusion_conf0p25_gate.md`
- `docs/report/aor_topk_fusion_conf0p001_gate.md`

本轮继续验证 `batch AOR DFL + pre-DFL top-k/filter + streaming heap + anchor block8` 是否存在叠加收益。实验固定当前 per-level RegMax12 detectcal clean、NCNN、输入 576、threads=8、packing=1。

### Normal threshold, conf=0.25

| Variant | Candidates | Decode speedup | Total speedup | Gate |
|---|---:|---:|---:|---|
| batch AOR | 8.93 -> 8.93 | 1.0040x | 1.0088x | HOLD |
| batch AOR + block8 | 8.93 -> 8.93 | 1.0447x | 1.0055x | HOLD |
| batch AOR + topk32 | 8.93 -> 8.93 | 0.9987x | 1.0090x | HOLD |

常规阈值下平均候选只有 `8.93`，pre-DFL top-k 没有裁剪空间。`anchor block8` 能让 decode 局部提升 `1.0447x`，但 decode/postprocess 只占总耗时约 `0.55 ms / 25 ms`，总 E2E 仍未达到 `1.01x` promotion gate。

### Dense threshold, conf=0.001

| Variant | Candidates | Decode speedup | Postprocess speedup | Total speedup | Gate |
|---|---:|---:|---:|---:|---|
| batch AOR + topk8 | 104.00 -> 24.00 | 1.1061x | 1.1214x | 1.0029x | HOLD |
| batch AOR + stream heap topk8 | 104.00 -> 24.00 | 1.1137x | 1.1289x | 0.9953x | HOLD |
| batch AOR + stream heap topk32 | 104.00 -> 80.74 | 1.0381x | 1.0434x | 1.0024x | HOLD |

密集候选压力下，top-k 与 batch AOR DFL 有明确的局部收益：topk8 将候选从 `104` 降到 `24`，postprocess 最好提升 `1.1289x`。但总 E2E 仍被 NCNN inference 主体吞没，没有超过 promotion gate。

### Updated technical conclusion

1. `batch AOR DFL` 和 `pre-DFL top-k` 都是正确的底层模块，但它们主要优化后处理的亚毫秒片段。
2. 在 `conf=0.25` 常规部署阈值，问题不再是候选过多，而是 class scan 与 NCNN inference 占主导；继续堆 top-k 不会带来主线收益。
3. 在 `conf=0.001` 高召回/密集候选模式，top-k + batch DFL 可作为可选加速开关，但不应替代默认路线。
4. 下一轮若继续方向一，应转向更深的 class-logit scan / 输出布局协同：例如 class-major -> anchor-block friendly 的导出布局、class top-1/top-k 头部结构、或把 class gate 下沉到模型导出图中，减少 native decoder 对 `80 classes x anchors` 的全量扫描。


## Anchor Block16 Class-Scan Follow-up

Source:

- `results/json/aor_topk_block16_conf0p25_gate.json`
- `docs/report/aor_topk_block16_conf0p25_gate.md`

在 top-k 融合后，继续实现 `PHYTIUM_ENABLE_ANCHOR_BLOCK16=1`，把 class-logit scan 从 4/8 个连续 anchor 扩展到 16 个连续 anchor，目标是减少 class loop 调用开销。

| Variant | Candidates | Decode speedup | Postprocess speedup | Total speedup | Gate |
|---|---:|---:|---:|---:|---|
| batch AOR | 8.93 -> 8.93 | 0.9663x | 0.9663x | 1.0105x | HOLD |
| batch AOR + block8 | 8.93 -> 8.93 | 1.0020x | 1.0020x | 1.0133x | HOLD |
| batch AOR + block16 | 8.93 -> 8.93 | 0.8209x | 0.8213x | 1.0120x | HOLD |

说明：本轮报告采用更严格 gate，要求 total E2E 与 postprocess 同时过线。`block16` 虽然在该次运行中 total speedup 看似超过 1%，但 decode/postprocess 实际明显变慢，属于 NCNN inference 抖动带来的假阳性，不能推广。

结论：

- `anchor_block16` 不进入主线，也不作为可选优化推荐。
- `anchor_block8` 正确但局部收益不足，继续保持 opt-in。
- 常规阈值下继续挖 class scan，需要从输出布局或模型头结构入手，而不是继续扩大 anchor block 宽度。

