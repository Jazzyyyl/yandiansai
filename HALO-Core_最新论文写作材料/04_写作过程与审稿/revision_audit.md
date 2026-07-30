# Revision Audit

- Original source: `04技术论文/赛题三_技术论文_YOLO11n飞腾CPU高效推理.docx`
- Revised source: `final_paper/paper.zh.md`
- Original paragraphs: 85
- Revised paragraphs: 73
- Near-identical revised paragraphs: 0，0.0%
- Mostly new revised paragraphs: 30，41.1%
- Likely deleted original paragraphs: 38，44.7%
- Addition-heavy: no
- Shallow-warning: no
- Verdict: **PASS — substantive rewrite**

## Interpretation

最高段落相似度为0.519，对应英文题名，不构成正文浅改。正文中最高的关键结果相似项为终稿第4.1节与初赛结果段，相似度0.383；二者共享项目对象和历史数字，但终稿改用统一4299帧四路线数据，并加入系统收益与K层收益的归属限制。审计未发现应重写却仍近似复制的段落。

## Major Structural Changes

| Original structure | Revised structure | Change type |
|---|---|---|
| 工程交付与候选自研双主轴 | D3000问题、系统总体效果与K层独立贡献单主线 | Argument rebuild |
| PyTorch→NCNN→576/DFL/Winograd候选 | PyTorch、ORT、初赛NCNN、HC-CV44四条冻结路线 | Baseline rebuild |
| 参数、框架、候选均称创新 | F/P/G/K/U归属账本，自研中心仅落在有消融证据的K/G | Claim recalibration |
| 多口径速度串成累计收益 | raw forward、semantic core、video segment、complete video分表 | Measurement rebuild |
| 初赛数字控制摘要与结论 | HC-CV44统一视频、相邻视频和COCO直接复验控制终稿 | Evidence replacement |

