# Revision 1 — Literature-Informed and Numerical Audit

## Red Thread

本文针对飞腾D3000上YOLO11n纯CPU视频检测的真实延迟问题，以NCNN为可控执行底座，以固定图的自研卷积和数据流为创新核心，并通过统一四路线与受控消融分别证明系统总体优势和自研独立贡献。

## Motivation Transfer

| Section | Motivation role | Fulfilled in final text? |
|---|---|---|
| Abstract | 压缩问题、方法、两层证据和边界。 | Yes，摘要两段完成完整弧线。 |
| Introduction | 从真实设备延迟收敛到固定shape、归属与验证缺口。 | Yes，第1.2节末给三个缺口，第1.3节给一问三贡献。 |
| Methods | 解释四层协同为何能处理上述缺口。 | Yes，第3.1节给设计原则，第3.3—3.5节给三个K机制。 |
| Results | 分层验证总体效果、独立贡献、质量与停止点。 | Yes，第4.1—4.7节逐层回答。 |
| Discussion | 分开回答系统价值、自研归属、机制、应用与外推。 | Yes，第5.1节直接回答归属。 |

## Introduction–Discussion Pairing

| Introduction claim/question | Resolution in Discussion | Status |
|---|---|---|
| 四路线能否在统一协议下说明最终系统位置。 | 5.1第1段将6.832×、2.444×、1.523×限定为系统差异。 | Resolved |
| 三项K是否有独立、正确、稳定收益。 | 5.1末段以单变量A/B、byte-identical和视频晋级限定独立贡献。 | Resolved |
| 一般ARM卷积思想如何变成D3000定向方法。 | 5.2从shape、8核并行、padding数据流与代码布局解释。 | Resolved |
| 速度优势是否接受精度和复现约束。 | 5.4给复现入口，5.5给外部效度；第4.6给0.003预算。 | Resolved |

## Numerical Audit

“Source anchor”均指本地、机器可读项目证据；外部文献只用于先例与框架能力，不为本项目数字背书。

| Numerical group in final text | Exact values or scope | Source anchor | Cross-section check | Verdict |
|---|---|---|---|---|
| Platform topology | 8C/8T；625–2500 MHz；L1 64 KiB；L2 512 KiB；L3 4 MiB；L4 8 MiB；64 B cache line | E-ID-03 | 2.1与4.5线程范围一致 | PASS |
| Model/input identity | 640×640；HC-CV44；NCNN commit `56775de...` | E-ID-01/02 | 摘要、2.1、5.4一致 | PASS |
| Unified video sample | 1223、1723、1353帧；总4299；3重启；5帧预热 | E-VID-01 | 2.3与4.1一致 | PASS |
| Four-route video forward | 182.135、65.154、40.614、26.660 ms | E-VID-01 | 摘要、表4-1、第6章一致 | PASS |
| Four-route complete chain | 198.009、81.920、59.015、48.839 ms | E-VID-01 | 表4-1和摘要一致 | PASS |
| Four-route forward speedups | 6.832×、2.444×、1.523× | Same-table recomputation from E-VID-01 | 摘要、4.1、5.1、第6章一致 | PASS |
| HC-CV44 chain shares | 54.59%、1.80%、43.61%；外围21.300 ms | E-VID-01 derivation | 4.1内部同边界计算 | PASS |
| Four-route accuracy | 0.391742、0.390591、0.390315、0.377431及各mAP50/mAP75 | E-ACC-03 | 表4-2标注不同图身份 | PASS |
| Frozen tensor protocol | 96张量；每视频32；4重启 | E-TEN-01 | 2.3与4.2一致 | PASS |
| Frozen tensor forward | 212.491、58.231、35.649、25.379 ms；对应P50/P95/CV | E-TEN-01 | 表4-3独立于视频主值 | PASS |
| Equal-semantic core | 36.269→26.252 ms；节省10.018；下降27.62%；1.382× | E-SEM-01 | 3.2、4.2均标复合F/G/K/U | PASS |
| Conv1 ablation | 31.59190→30.53475；1.08075 ms；3.423%；6/6 | E-K1 | 摘要、表4-4、第6章一致 | PASS |
| Conv7 ablation | 30.49045→29.94920；0.55570 ms；1.823%；6/6 | E-K7 | 摘要、表4-4、第6章一致 | PASS |
| Conv2 tensor ablation | 29.97485→29.20595；0.85630 ms；2.863%；6/6 | E-K2 | 与视频0.705737分开 | PASS |
| Conv2 adjacent video | 27.378968→26.673231；0.705737；49.548530→48.864424；P95 62.130437→61.389746 | E-HC44-01/02 | 表4-5与第6章一致 | PASS |
| Fixed100 stability | mean 29.132689；P50 28.866678；P95 31.071056；CV 0.302209% | E-HC44-03 | 仅4.4辅助稳定性使用 | PASS |
| Thread scaling | 87.3133、50.2697、33.8547、29.3460 ms；2.975×；37.19% | E-THR | 表4-6与4.5解释一致 | PASS |
| Historical PMU | cycles/input -8.019%；IPC +27.864%；instructions/input +17.611% | E-PMU-HIST | 4.5明确旧身份，不进入主结论 | PASS |
| Final COCO budget | 0.379838604→0.377431361；差-0.002407244；预算0.003 | E-ACC-01/02 | 摘要、表4-7、第6章一致 | PASS |
| Registry status | 84总数；49 PASS；13 COMPLETED；13 INVALID；4 FAIL；4 NOT_TRIGGERED；1 NOT_RUN | E-NEG registry | 4.7明确不等于84项正式实验 | PASS |
| Application throughput | 48.839 ms→20.48 FPS | E-VID-01 same-table conversion | 4.1与5.3一致 | PASS |

## Cross-Section Motivation Audit

- Problem–solution arc: 第1.3节询问统一协议、精度预算和自研独立收益；第5.1节以系统倍率与K层消融分职作答；第5.5节限定外推并给下一证据顺序。弧线闭合。
- Parallel theme order: 引言依次提出真实设备延迟、归属和验证缺口；结果依次给总体速度、归因、平台/质量和失败；讨论依次解释归属、机制、应用/复现和局限。主题顺序一致。
- Terminology: “后端前向”“等语义核心”“视频推理段”“完整视频链”在第2.3节定义，后文未互换。
- Claim strength: 不使用“ARM SOTA”“通用最优”“严格无损”或“纯K 6.832×”表述。
- Revision verdict: **PASS**。

