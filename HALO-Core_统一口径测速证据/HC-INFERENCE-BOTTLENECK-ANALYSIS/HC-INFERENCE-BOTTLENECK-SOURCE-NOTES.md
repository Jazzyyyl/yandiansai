# HC-INFERENCE-BOTTLENECK-ANALYSIS source notes

## Reporting job

- Question: calculate the current HALO-Core end-to-end latency composition and identify the longest pipeline stage, operator family, kernel branch, and feature-map resolution.
- Audience: technical.
- Decision supported: choose the next speed experiment while keeping every optimization contribution independently measurable.
- Current route: final HALO model + D4 tail + RT7 runtime, input size 640.
- Formal comparison baseline: preliminary YOLO640 under the unified formal protocol.
- Formal population: three complete videos, 4,299 frames in total, three independent restarts per route and scene.
- Success criterion: every reported percentage has an explicit denominator and is reproducible from the evidence snapshot and SQL.

## Evidence inventory

1. `../HC-UNIFIED-R4-CONSOLIDATED.json`: authoritative formal end-to-end stage timing, scene timing, restart stability, and baseline comparison.
2. `HC-INFERENCE-BOTTLENECK-EVIDENCE.csv`: bounded normalized snapshot used by the report. Formal rows were reconciled to the consolidated JSON. Source-timer rows were collected on the Phytium host from the final HALO model.
3. `HC-INFERENCE-BOTTLENECK-ANALYSIS.sql`: SQLite queries used to produce every report chart and audit table.
4. `../HC-RT7-1X1-R1-evidence.tar`: retained RT7 A/B evidence showing that the runtime-only change is the exact pack8 FP16 1×1 microkernel.

## Metric definitions

- End-to-end total: `read + preprocess + inference + decode + NMS + draw + encode`, in milliseconds per processed frame. The formal weighted component sum differs from the weighted total by only -0.0000127 ms because source values are rounded independently.
- Stage share: stage mean latency divided by formal end-to-end mean latency for the same route.
- Optimization contribution: `(baseline stage ms - HALO stage ms) / (baseline total ms - HALO total ms)`.
- Source-operator share: equal-weight mean across three independent source-timer restarts divided by the equal-weight mean network latency from the same profiled runs.
- RT7 hit share: total time inside the four selected microkernel calls divided by total network latency from the same RT7 hit-profile run; it is not divided by the formal video total.
- Scene I/O: video read plus video encode. “Other” is the remainder after inference and I/O and includes preprocessing, output decode, NMS, drawing, and rounding residual.

## Profiling protocol and robustness

- General source timers: final HALO model, base NCNN instrumented build, 640 input, 8 NCNN threads, OpenMP setting 2, CPU affinity 0-7, same 100-tensor input corpus. Restart 1 covered 1,002 profiled forwards; restarts 2 and 3 covered 102 each.
- General source-timer network means: 32.6752, 33.0287, and 32.7736 ms; CV 0.454%.
- Convolution means: 21.7874, 21.8557, and 21.7430 ms; CV 0.213%.
- RT7 exact-hit profiler: same final model and shape-selection conditions as RT7, three 102-forward restarts. Selected-kernel totals were 1.7707, 1.8169, and 1.7681 ms; CV 1.256%.
- Formal base-runtime inference was 32.7776 ms and the source-timer mean was 32.8258 ms, a 0.147% difference. This supports using the instrumented build for operator ranking.
- Formal RT7 inference was 0.2329 ms faster than the base runtime. Because RT7 changes only the selected 1×1 convolution path, the operator ranking cannot plausibly flip, but its exact percentages remain base-instrumented proxy values.

## Chart map and visual contracts

| Report segment | Question | Form | Fields | Supported claim | Palette policy |
|---|---|---|---|---|---|
| Complete pipeline | Which end-to-end stage is longest? | Horizontal bar | stage, latency_ms | Network forward is 59.53% and the largest single stage | Sequential blue, direct values |
| Saved latency | Which stages created the measured gain? | Signed horizontal bar | stage, saved_ms | Network forward generated 95.75% of the 3.990 ms saving | Diverging blue/orange, zero line |
| Operator family | Which internal operator family is longest? | Horizontal bar | operator, latency_ms | Convolution is 66.40% of profiled network time | Sequential blue, direct values |
| Convolution branch | Which convolution algorithm branch is longest? | Horizontal bar | branch, latency_ms | SGEMM is 11.93 ms and the largest convolution branch | Sequential blue, direct values |
| Convolution resolution | At which feature-map resolution is convolution concentrated? | Horizontal bar | resolution, latency_ms | 80×80 contributes 7.87 ms and 36.09% of convolution time | Sequential blue, direct values |

All five charts use horizontal bars because every question is a ranked same-unit category comparison with long labels. The repeated family is intentional; no chart is a time trend, distribution, or composition-over-time question.

## Required technical-report structure mapping

| Required role | Visible report section |
|---|---|
| Title | `HALO-Core 当前推理耗时与瓶颈诊断` |
| Technical summary | `技术结论` |
| Key findings with visual evidence | Pipeline, saved-latency, operator, branch, and resolution sections |
| Scope, data, and definitions | `口径：当前、占比与贡献分别怎么算` |
| Methodology | Merged into the scope/definitions section because the calculation is descriptive rather than inferential |
| Limitations and robustness | `稳健性成立，但层级结论仍有一条边界` |
| Recommended next steps | `下一轮实验优先级` |
| Further questions | `仍需回答的两个问题` |

## SQL verification

- Status: passed before packaging on 2026-07-28.
- Receipt: JSON parsed; 87 normalized evidence rows loaded into SQLite; all 10 named queries executed; expected row counts matched; all 7 exposed snapshot datasets matched their SQL outputs within 0.000002 ms or percentage points; all formal-route rows use 4,299 frames.

## Portable report verification

- Structural verification: passed. The self-contained HTML contains 22 report blocks, 5 charts, and 4 tables, and its embedded canonical artifact matches the source artifact.
- Real-browser verification: passed at 1200×900 and 390×844. Both viewports reached reader state `ready`; all 5 chart SVGs and all 4 tables were visible with non-zero geometry; page overflow was 0 px; console errors and external requests were both zero.
- Provenance interaction: passed. The chart source dialog opened, exposed the `current_stages` dataset, the 4,299-frame filter, and the exact SQLite query.
- Packaging-tool note: the bundled virtual-time static-SVG extractor remained in `fallback` state on the installed headless-shell, while the same self-contained report reached `ready` immediately in a normal headless Chromium session. The delivered HTML therefore uses the validated live chart reader plus its semantic table fallback, without pre-extracted static SVGs.
