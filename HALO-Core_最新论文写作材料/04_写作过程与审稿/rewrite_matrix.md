# Rewrite Matrix

## Red Thread

本文面向飞腾 D3000 纯 CPU 视频检测，通过框架底座与自研卷积/数据流协同优化 YOLO11n；统一四路线证明最终系统的总体优势，单变量消融与真实视频晋级证明自研部分的独立、稳定和可复现贡献。

## Section Role Map

| Section | Current Role | Motivation Job Needed | Heading/Surface Decision | Main Defect | Action |
|---|---|---|---|---|---|
| 摘要 | 初赛系统与候选路线摘要 | 给出 D3000 问题、HALO-Core、自研核心和最终证据 | 平台/模型优先，NCNN 不进标题 | 数字过期、创新归属混合 | REWRITE |
| 1 绪论 | PyTorch→NCNN 工程演进 | 建立真实设备延迟、具体热点和归因缺口 | 三节收敛到研究问题与三项贡献 | 背景堆叠、双主线 | REWRITE/MERGE |
| 2 平台与协议 | 环境和旧基线 | 先定义四路线、计时边界与精度合同 | 新增 F/P/G/K/U 归属 | 路线和口径漂移 | REWRITE |
| 3 方法 | 量化、图转换、候选优化清单 | 以自研 Conv1/7/2 为主体，框架层简述 | HALO-Core 分层体系 | method-recipe、NCNN 叙事过重 | REWRITE/DELETE |
| 4 结果 | 旧 203.47→36.9476 与候选结果 | 总体效果→张量证据→K 消融→视频晋级→精度/失败 | 四路线主表居首 | metric-dump、身份过期 | REWRITE |
| 5 讨论与应用 | 创新点重复和未来计划 | 解释归属、机制、应用、复现与限制 | 合并原应用章 | discussion-repeat、外推过强 | REWRITE/MERGE |
| 6 结论 | 重复候选路线 | 只回答已验证的问题 | 一段式收束 | 新增未证实计划 | REWRITE |

## Paragraph/Unit Rows

| Section | Unit ID | Current Function | Motivation Link | Operation | Intended Move | Evidence Source | Model Pattern | Target Length | Logic Change | Decision |
|---|---|---|---|---|---|---|---|---:|---|---|
| 摘要 | A1 | 旧系统背景 | D3000 纯 CPU 完整问题 | REWRITE | background/problem | C006/C014；E-ID-03 | 动机→缺口 | 120字 | 从框架起点改为平台问题 | KEEP NEW |
| 摘要 | A2 | 路线清单 | 框架底座+自研中心 | REWRITE | method | E-ID-01；E-K1/K7/K2 | 分层方法 | 180字 | 显式区分归属 | KEEP NEW |
| 摘要 | A3 | 旧速度和精度 | 四路线总体+消融独立贡献 | REWRITE | key result/significance | E-VID-01/02；E-HC44；E-ACC | 结果→意义 | 250字 | 使用最终统一证据 | KEEP NEW |
| 1.1 | I1 | 泛化背景 | 真实设备延迟 | REWRITE | territory/problem | C006/C007/C014/C037 | 设备实测优先 | 380字 | 删除泛泛 AI 背景 | KEEP NEW |
| 1.2 | I2 | 算法罗列 | 模型、量化、系统三组先例 | REWRITE | prior work | C001/C003/C029-C033/C039-C044 | 分类综述 | 750字 | 承认先例再收敛缺口 | KEEP NEW |
| 1.3 | I3 | 优化清单 | 可检验研究问题 | ADD | gap/problem statement | confirmed_motivation | 缺口→响应 | 220字 | 建立 Results 承诺 | KEEP NEW |
| 1.3 | I4 | 五项“创新” | 三项有证据贡献 | REWRITE | contribution | E-VID/E-K/E-ACC | 动作+机制+验证 | 360字 | 删除公共参数和候选路线 | KEEP NEW |
| 2.1 | P1 | 简略环境 | D3000 针对性 | REWRITE | materials/implementation | E-ID-03；C048 | 平台表+边界 | 350字 | 补 ISA/缓存/编译身份 | KEEP NEW |
| 2.2 | P2 | 新旧基线混用 | 四路线公平合同 | REWRITE | evaluation | E-VID-01；C058/C059 | 先定义再比较 | 420字 | 只保留四条正式路线 | KEEP NEW |
| 2.2 | P3 | 无归属 | F/P/G/K/U 记账 | ADD | rationale | source_map | 归属矩阵 | 300字 | 先约束“自研”用语 | KEEP NEW |
| 2.3 | P4 | 图/视频口径混合 | 四种计时边界 | REWRITE | evaluation | E-VID/E-TEN/E-SEM | 定义→统计 | 500字 | 禁止跨边界相减 | KEEP NEW |
| 2.4 | P5 | 一致性替代精度 | 精度与正确性分职 | REWRITE | evaluation | E-ACC/E-K-CORR；C049 | 质量门 | 350字 | COCO 与 byte-identical 分开 | KEEP NEW |
| 3.1 | M1 | 流程图 | 分层体系 | REWRITE | design overview | confirmed_contribution | 系统层级图 | 350字 | K 层视觉强调 | KEEP NEW |
| 3.2 | M2 | 后端大段介绍 | 框架/配置/图层交代 | MERGE | implementation/boundary | C039-C042；E-SEM | 简述底座 | 420字 | 让位于自研章节 | KEEP NEW |
| 3.3 | M3 | 无当前 Conv1 | no-pad/Ho16 | ADD | design need→implementation→rationale | E-K1；C031/C052 | 热点特化 | 450字 | 具体到目标 shape 和 fallback | KEEP NEW |
| 3.4 | M4 | 无当前 Conv7 | 最小边界 padding+outlined | ADD | design need→implementation→rationale | E-K7；C051 | 数据流特化 | 450字 | 消除“权重稀疏”歧义 | KEEP NEW |
| 3.5 | M5 | 无当前 Conv2 | shape-first+outlined-H10 | ADD | design need→implementation→rationale | E-K2/E-HC44；C029/C055 | 形状优先 | 500字 | 解释最终版本差异 | KEEP NEW |
| 3.6 | M6 | 候选堆叠 | 门禁与非加和性 | REWRITE | procedure/rationale | E-NEG/E-K-CORR | 逐级晋级 | 420字 | 失败不再抢主线 | KEEP NEW |
| 4.1 | R1 | 旧非统一倍率 | 四路线总体结果 | REWRITE | headline/evidence/comparison | E-VID-01/02 | 主表先行 | 520字 | 只计算同表倍率 | KEEP NEW |
| 4.2 | R2 | 单图/旧口径 | 冻结张量和等语义核心 | ADD | evidence/interpretation | E-TEN-01/E-SEM-01 | 分层解释 | 420字 | 解释 25.379 与 26.660 不冲突 | KEEP NEW |
| 4.3 | R3 | 旧 packing/Winograd 消融 | 三项 K 单变量 | REWRITE | ablation/evidence/mechanism | E-K1/K7/K2/K-CORR | 受控 A/B | 650字 | 独立贡献取代旧候选 | KEEP NEW |
| 4.4 | R4 | 无最终视频增量 | Conv2 视频晋级 | ADD | externalization/evidence | E-HC44-01/02/03 | 微基准→全链 | 420字 | 证明收益进入部署链 | KEEP NEW |
| 4.5 | R5 | 旧线程描述 | 当前线程扩展与耗时占比 | REWRITE | mechanism/interpretation | E-THR；E-VID | 平台证据 | 450字 | PMU 仅历史旁证 | KEEP NEW |
| 4.6 | R6 | 旧精度 | 最终 COCO 与一致性 | REWRITE | quality/evidence | E-ACC/E-AUDIT | 预算判定 | 430字 | 明确非零损失 | KEEP NEW |
| 4.7 | R7 | 候选宣传 | 负结果/选择纪律 | REWRITE | robustness/limitation | E-NEG-01…04 | 失败台账 | 350字 | 用失败解释停止点 | KEEP NEW |
| 5.1 | D1 | 创新重述 | 总体与自研归属 | REWRITE | answer/significance | E-VID/E-SEM/E-K | F/P/G/K/U 解读 | 420字 | 6.83×≠纯 K | KEEP NEW |
| 5.2 | D2 | 机制泛化 | 有效原因与先例边界 | REWRITE | mechanism/prior comparison | C029-C033/C051-C055 | 一般先例→具体实现 | 400字 | 不宣称发明一般概念 | KEEP NEW |
| 5.3 | D3 | 泛化应用 | 条件化应用价值 | REWRITE | implication | E-HC44 | 现实场景 | 250字 | 不用想象替代实测 | KEEP NEW |
| 5.4 | D4 | 材料列表 | 可复现命令、哈希、预期输出 | REWRITE | reproducibility | E-ID-01/02；复现包 | 命令→证据 | 450字 | 与 README 闭环 | KEEP NEW |
| 5.5 | D5 | 乐观未来计划 | 证据边界 | REWRITE | limitation | confirmed_contribution | 边界→下一证据 | 300字 | 单平台/单图/无强外部库同机基线 | KEEP NEW |
| 6 | C1 | 候选总结 | 回答研究问题 | REWRITE | answer/closure | E-VID/E-K/E-ACC | 结果→归属→边界 | 420字 | 无新结果和候选路线 | KEEP NEW |

## Section Audit Targets

每章成稿后按“必需动作、红线推进、数字追溯、主张强度、引用完整、无写作过程元叙事”六项检查；所有结果段必须能够回指第 1.3 节的总体效果、独立贡献或质量/可复现承诺。
