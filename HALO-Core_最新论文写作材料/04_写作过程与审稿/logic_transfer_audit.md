# Logic Transfer Audit

## Executive Verdict

- Logic transfer verdict: **PASS**。终稿不是在初赛段落上追加新数字，而是把“双主轴候选清单”重构为“D3000问题—统一协议—HALO-Core方法—总体效果—独立归因—边界与复现”的单一论证链。
- Strongest transferred pattern: Results 采用“研究承诺—同边界证据—可解释对照—归因限制—下一层验证”的层级结构，四路线与K层消融不再共享同一收益口径。
- Weakest section: 第5.5节局限。其证据诚实但以缺失项为主，尚不能像第4章那样形成强实验证据。
- Sections requiring another rewrite: 无。第5.5节需要的是新增同身份PMU、强基线和第二平台实验，而不是在现有证据上继续润色。

## Whole-Paper Argument Lineage

| Anchor | Original Manuscript | Revised Manuscript | Improvement Type | Pass/Fail |
|---|---|---|---|---|
| Abstract motivation | 从PyTorch、ONNX、NCNN工程迁移和多条候选路线起笔。 | 从无专用加速卡CPU视频检测中“FLOPs不能代表真实延迟”的问题起笔。 | problem-first；删除工具链开场 | PASS |
| Introduction opening problem | 用边缘智能与国产平台的一般价值建立背景。 | 首段限定工业巡检、本地安防、CPU持续运行与真实设备延迟。 | background-stack→concrete deployment problem | PASS |
| Introduction gap sentence | 缺口分散在后端、DFL、Winograd等待优化项中。 | 第1.2节末给出固定shape、收益归属和多层验证三个可检验缺口。 | gap-vague→operational gap | PASS |
| Final Introduction promise | 五项创新混合公共参数、候选和未来方向。 | 三项承诺分别对应四路线系统、Conv1/7/2自研实现和分层验证。 | list-of-features→evidence-linked promises | PASS |
| Methods rationale sentence | 按框架迁移、packing、线程和候选内核依次说明“做了什么”。 | 第3.1节以shape、数据流与晋级门解释“为何这样设计”，第3.3—3.5节再落实实现。 | method-recipe→need/choice/rationale | PASS |
| First Results headline | 使用历史203.47→36.9476 ms概括初赛默认路线。 | 第4.1节直接报告统一4299帧协议下HC-CV44在四路线中延迟最低。 | stale headline→frozen-protocol finding | PASS |
| Discussion first answer sentence | 重复列出创新点和候选路线。 | 第5.1节先说明四路线与单变量消融回答不同问题。 | discussion-repeat→direct attribution answer | PASS |
| Discussion closing implication | 以更多候选作为乐观下一步。 | 第5.5节按当前PMU、Conv1/7视频A/B、强基线、第二平台排序补证。 | open-ended future work→evidence-priority closure | PASS |

## Section Logic Comparison

| Section | Original Logic | Learned Target Logic | Revised Logic | Evidence of Transfer | Verdict |
|---|---|---|---|---|---|
| Abstract | 工程路线与未来候选并列，最后给初赛速度。 | 问题→缺口→方法→关键证据→限定意义。 | CPU真实延迟问题→HALO-Core与三项K→四路线总体→K消融/视频→COCO预算→归属结论。 | 摘要中的26.660 ms、三项配对节省、0.705737 ms和0.377431分别对应第4.1、4.3、4.4、4.6节。 | PASS |
| Introduction | 一般背景→比赛自评→工程路线清单。 | 具体问题→相关进展→未解缺口→研究问题→证据承诺。 | D3000部署约束→模型/图/ARM卷积先例→三个缺口→一问三贡献。 | 第1.3节三个贡献在第4章均有唯一验证位置。 | PASS |
| Methods | 按工具、参数和候选依次介绍，公共能力与自研混合。 | 设计需要→实现选择→机制理由→验证条件。 | 四层体系与记账→底座边界→Conv1/7/2机制→晋级门。 | 每个K小节给目标shape、原始开销、专用路径、守卫与fallback；结果数字留第4章。 | PASS |
| Results | 多口径数字并列，历史端点和候选microbench可互相相减。 | 问题/承诺→证据→对照→解释→下一验证层。 | 四路线总体→冻结张量/等语义→K消融→Conv2视频→线程/PMU→精度→负结果。 | 表4-1至4-7逐层冻结不同控制条件；正文明确禁止跨边界和跨父版本相加。 | PASS |
| Discussion | 再次列创新和应用，几乎重复方法与结果。 | 直接回答→机制/意义→先例边界→应用→限制。 | F/P/G/K/U归属答案→D3000机制→条件化应用→复现→外部效度。 | 第5.1节解释总倍率不等于K；第5.2节不宣称一般概念首创；第5.5节给缺失证据。 | PASS |

## Paragraph Function Transfer

| Section | Paragraph Slot | Original Function | Target Function Template | Revised Function | Transfer Quality |
|---|---:|---|---|---|---|
| Abstract | P1 | 罗列部署后端与候选。 | motivation→gap→method identity | 定义CPU真实延迟问题，定位NCNN为载体，引出三项K与协同门。 | Strong |
| Abstract | P2 | 给初赛主路线与速度路线数字。 | evidence→interpretation→boundary | 分开四路线总体、K层独立、Conv2视频与COCO预算。 | Strong |
| Introduction | 1.1 P1 | 宽泛应用背景。 | concrete territory/problem | CPU持续视频检测与设备实测延迟。 | Strong |
| Introduction | 1.2 P1—P4 | 软件/候选清单。 | prior-progress classes→unresolved gap | 模型级、图级、ARM卷积三级先例，末段收敛三个缺口。 | Strong |
| Introduction | 1.3 P1 | 无独立研究问题。 | testable question | 用0.003预算、统一合同和K层独立收益定义问题。 | Strong |
| Methods | 3.1 P1—P2 | 流程概览。 | design overview→principles | 先分层记账，再给shape、数据流和门禁原则。 | Strong |
| Methods | 3.3—3.5首段 | 无当前最终K方法。 | design need | 每节从目标shape与父路径开销开始。 | Strong |
| Methods | 3.3—3.5次段 | 候选实现细节混杂。 | implementation choice→rationale→fallback | 分别说明no-pad/Ho16、最小边界、shape-first/H10和完整守卫。 | Strong |
| Results | 4.1 P1 | 历史端点陈述。 | headline finding→comparison→attribution | 同表四路线倍率后立即限定为系统复合差异。 | Strong |
| Results | 4.3 P1—P2 | packing、576、Winograd等不同对象的单项表。 | controlled ablation→mechanism→non-additivity | 三项K共享96张量合同，报告6/6和byte-identical，并禁止相加。 | Strong |
| Discussion | 5.1 P1 | 创新点重述。 | direct answer | 明确主表与消融回答不同问题。 | Strong |
| Discussion | 5.5 P1—P2 | 乐观路线展望。 | limitation→next evidence | 限定单平台/单图，按影响结论强度排序补证。 | Strong |

## Results Narrative Transfer

| Result Subsection | Introduction Promise Tested | Evidence Used | Interpretation Added | Transition/Implication | Verdict |
|---|---|---|---|---|---|
| 4.1 四路线统一视频 | 最终完整系统在统一协议下是否更优。 | 4299帧×3重启，表4-1；同一COCO评估器，表4-2。 | HC-CV44最低延迟，但差值含F/G/K/U；前向占54.59%。 | 需要剥离视频I/O并校正输出语义。 | PASS |
| 4.2 冻结张量与等语义 | 不同后端比较是否仍由计算路径和相同检测语义支撑。 | 96冻结张量表4-3；36.269→26.252 ms semantic core。 | 25.379与26.660不冲突；10.018 ms仍是复合收益。 | 需要单开关隔离K。 | PASS |
| 4.3 三项K消融 | 自研Conv1/7/2是否有独立正贡献。 | 三组6次配对、control/candidate、byte-identical，表4-4。 | 三项均稳定获胜，但不同父版本条件效应不可相加。 | 需要证明至少一项进入真实视频。 | PASS |
| 4.4 Conv2视频晋级 | 微基准收益能否贯通部署链。 | HC-CV40→44三场景×3配对、均值、P95、完整链及fixed100。 | 张量收益在视频中收缩但未消失，0.85630与0.705737不重复计账。 | 继续检查线程与硬件机制。 | PASS |
| 4.5 线程与PMU | 方法是否体现D3000多核与数据流约束。 | 1/2/4/8线程曲线；旧身份PMU。 | 8线程必要但效率仅37.19%；PMU只作历史机制旁证。 | 速度必须接受最终质量门。 | PASS |
| 4.6 精度与审计 | 最终系统是否在0.003预算内且判定链透明。 | COCO 5000图、父/最终差值、R2/R3不可变证据。 | 结论是预算内损失，不是无损；测量与判定分离。 | 以失败台账说明停止点。 | PASS |
| 4.7 负结果 | 最终版本是否由预先门槛而非事后挑选得到。 | 84条registry状态分布与代表性DROP/INVALID。 | 条目不等于84项正式实验，失败定义HC-CV44停止点。 | 进入第5章归属与边界回答。 | PASS |

## Seven-Anchor Coherence Test

| Anchor | Revised location | Role in one problem–solution–evidence–resolution arc | Verdict |
|---|---|---|---|
| Abstract motivation | 摘要第1句 | 参数量/FLOPs不足以解释国产CPU真实延迟。 | PASS |
| Introduction problem | 1.1第1句 | 无GPU/NPU条件下需要持续视频检测。 | PASS |
| Main gap | 1.2末段 | 固定shape、收益归属、部署证据仍缺。 | PASS |
| Introduction promise | 1.3贡献3 | 双层验证总体效果与独立贡献。 | PASS |
| Methods rationale | 3.1第1段 | 四层分解把NCNN载体与K核心分开。 | PASS |
| Results headline | 4.1第1句 | HC-CV44在冻结四路线中延迟最低。 | PASS |
| Discussion answer | 5.1第1句 | 四路线与单变量消融回答不同问题。 | PASS |
| Discussion closure | 5.5末句 | 下一步按同身份PMU、K视频、强基线和第二平台补证。 | PASS |

## Shallow Patch Check

| Warning Sign | Observed? | Evidence | Required Fix |
|---|---|---|---|
| Same paragraph order with sentence-level polish | No | revision_audit：0个近似相同段落；44.7%原段落判定被删除。 | 无 |
| Mostly append-only revision | No | 73个终稿段落中41.1%为mostly new；章节从7章候选清单重构为6章证据链。 | 无 |
| New claims without evidence bank support | No | 36条写作理由均PASS；速度、精度、消融、PMU和哈希均映射source_map/evidence_bank。 | 无 |
| Results still metric-dump style | No | 每个4.x小节均有承诺、对照、解释和向下一证据层的过渡。 | 无 |
| Discussion repeats Results without resolving motivation | No | 第5.1节解释归属，第5.2节解释机制，第5.5节限制外推；不再重列全部表格。 | 无 |
| LaTeX formatting work displaced writing logic | No | canonical manuscript为paper.zh.md；TeX、Word和PDF均由同一文本生成，逻辑审计先于版式收口。 | 无 |

