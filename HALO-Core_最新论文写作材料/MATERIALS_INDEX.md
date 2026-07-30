# 材料索引与证据对照

## 1. 本地来源 REF001–REF028

| 来源 | 包内位置 | 论文用途 |
|---|---|---|
| REF001–REF002 | `03_初赛与研究材料/初赛技术论文.docx` / `.pdf` | 初赛叙事、方法演进和原始结构的对照 |
| REF003、REF024 | `02_核心证据/01_最终版本身份/` | HC-CV44 唯一最终身份、模型哈希、速度和精度入口 |
| REF004、REF025 | `02_核心证据/02_统一视频四路线/` | 同一视频输入的 PyTorch、ORT、初赛 NCNN 和 HC-CV44 横评 |
| REF005、REF026 | `02_核心证据/03_严格张量与卷积消融/` | 96 张量严格横评、等语义 NCNN 核心比较、三项卷积单变量消融 |
| REF006、REF027 | `02_核心证据/04_COCO精度/` | COCO val2017 5000 图最终精度和精度预算 |
| REF007–REF014 | `02_核心证据/05_专家意见整改/` | 评审意见映射、收益归属、飞腾 PMU、横向对比和负结果边界 |
| REF015–REF016、REF028 | `02_核心证据/06_实验台账与一致性/` | 实验演进、KEEP/DROP/FAIL/INVALID 台账和最终一致性审计 |
| REF017–REF023 | `02_核心证据/07_复现说明/` | 卷积优化增补、实验交接、基础提交和产物哈希 |

REF029–REF063 是竞赛要求、高效检测、ARM 卷积、端侧基准、量化与执行框架的外部一手来源。完整 URL、来源类型和用途见 `03_初赛与研究材料/source_index.md`；正文引用条目见 `01_论文终稿/references.bib`。

## 2. 主张到证据的快速定位

| 主张 | 首选文件 | 辅助复核 |
|---|---|---|
| 最终部署主值 26.673231 ms | `02_核心证据/01_最终版本身份/HALO-Core_当前唯一最终版本_HC-CV44.json` | `02_核心证据/evidence_bank.md` 的 E-HC44-01 |
| 四路线速度竞争力 | `02_核心证据/02_统一视频四路线/report.json` | E-VID-01、E-VID-02 |
| 剥离视频 I/O 的前向横评 | `02_核心证据/03_严格张量与卷积消融/report.json` | E-TEN-01 |
| 初赛至终稿的等语义复合升级 | 同上 | E-SEM-01；不归因为纯卷积收益 |
| 三项飞腾定向卷积优化 | 同上 | E-K1、E-K7、E-K2；三项节省不机械相加 |
| 最终精度与预算 | `02_核心证据/04_COCO精度/HC-CV44_COCO_final_report.json` | E-ACC-01–E-ACC-03 |
| 飞腾 D3000 线程扩展 | `02_核心证据/03_严格张量与卷积消融/report.json` | E-THR；线程配置属于系统参数收益 |
| PMU 机制证据 | `02_核心证据/05_专家意见整改/04_飞腾平台针对性与Perf.md` | 历史模型身份的旁证，不写成 HC-CV44 当前硬件计数 |
| 失败样本与选择纪律 | `02_核心证据/06_实验台账与一致性/registry.csv` | E-NEG-01–E-NEG-04 |

## 3. 写作过程材料

| 文件 | 作用 |
|---|---|
| `confirmed_motivation.md` | 冻结论文要解决的核心问题 |
| `confirmed_contribution.md` | 冻结系统、图/模型、自研内核和上游能力的收益边界 |
| `original_logic_map.md` / `rewrite_matrix.md` | 初赛结构到终稿结构的迁移与改写动作 |
| `section_blueprints.md` / `writing_rationale_matrix.md` | 章节职责、论证顺序和写作决策 |
| `rhetorical_polish_audit.md` | 减少防御性表述、突出竞争力的润色审计 |
| `terminology_and_abstract_audit.md` | 摘要聚焦、共识术语和实验内部编号替换检查 |
| `review_outputs/` / `structured_review.md` | 方法、贡献与表达三路审稿及汇总 |

## 4. 生成与交付审计

- `05_生成与校验/scripts/build_final_paper.py`：终稿生成脚本，保留为生成溯源。
- `05_生成与校验/current_artifact_manifest.md`：本材料包中当前终稿、图片的准确哈希和角色。
- `05_生成与校验/generation_snapshot_manifest.md`：润色前生成快照，仅作过程溯源，不作为当前文件哈希依据。
- `05_生成与校验/word_report.zh.md` 和 `latex_report.md`：Word/PDF/LaTeX 交付检查。
- `05_生成与校验/integrity_audit.md`：论文与证据的完整性结论。
- `MANIFEST.sha256`：本材料包的逐文件哈希清单，不包含自身。
