# HALO-Core 总决赛完整执行计划

版本：v1.1（48小时HALO-Core集中攻坚版）  
依据：《HALO-Core 总决赛攻坚方案 v2.0》、初赛作品证据审查结果  
计划起点：H0（四卡实验窗口正式启动时刻）  
当前唯一活动窗口：连续48小时，只完成HALO-Core代码、训练、部署、验证和优化记录；论文、PPT、视频、展架在候选冻结前全部暂停

## 1. 总目标与唯一主线

### 1.1 总目标

在相同 YOLO11n、相同 640 输入、相同 FP32、相同 NCNN 版本、相同 8 线程和相同测试链路下，完成 HALO-Core-640 的训练、导出、飞腾部署和材料闭环，证明：

1. COCO val2017 full 精度接近 B0-Y11N-640；
2. model+tail 和正式视频链路均取得可重复的真实加速；
3. 所有主张均能追溯到原始 JSON/CSV、命令、模型 hash 和环境记录；
4. 论文、PPT、演示视频和答辩口径完全一致。

### 1.2 唯一研发主线

- 正式基线：`B0-Y11N-640`。
- 正式候选：`HALO-Core-640`。
- 唯一训练回退：`HALO-Core-Safe`，仅将 P3 tower width 从 40 恢复到 48。
- 最终工程保底：稳定 B0 + 已验证的视频链路优化。它只用于保证现场演示，不包装为 HALO-Core 成果。

### 1.3 暂停事项

- 不开展 YOLO26、YOLO11s 等外部模型横向对比。
- 不搜索更多 RegMax、中心分布或多种 HALO 结构。
- 不扩展 CrossKD、动态 bin、复杂注意力和新的量化路线。
- 576 路线保留为历史速度路线，不再作为总决赛核心创新。
- packing false→true 只作为错误配置诊断案例，不再表述为自研算法创新。
- 48小时攻坚期间不修改论文、PPT、展架和正式演示视频；材料问题只进入待办清单，不占用研发和GPU窗口。
- 不为“材料看起来完整”提前固化未通过门禁的数字或结论。

### 1.4 48小时窗口的唯一产出

48小时结束时只要求交付五类硬结果：

1. 可复现的B0公平基线；
2. 可训练、可导出、可在飞腾运行的HALO-Core代码；
3. HALO-Core最终或阶段最优权重；
4. COCO/子集精度、model-only、model+tail和解码一致性原始证据；
5. 能量化每项结构、训练和部署优化贡献的优化台账。

材料制作在上述五项冻结后另行启动。

## 2. 成功门槛

| 级别 | 精度 | model+tail | 正式输出视频 | 其他要求 |
|---|---:|---:|---:|---|
| 必达线 | mAP50-95 ≥ 0.3873 | ≥ 1.08× | ≥ 1.05× | ΔAP ≥ -0.003；p95 不恶化；ONNX/NCNN 平均匹配 IoU ≥ 0.99 |
| 冲奖线 | mAP50-95 ≥ 0.3890 | ≥ 1.12× | ≥ 1.07× | AP_S 损失≤0.5 AP；AP75 损失≤0.4 AP；三段视频均稳定提升 |

所有加速比只允许在同模型输入、线程、packing、CPU 亲和性、编译参数和测量链路下计算。PyTorch→NCNN 的系统迁移收益可以单独报告，但不得与 HALO-Core 结构收益混算。

## 3. 组织方式与责任边界

用四条责任线推进；人数不足时，可由同一成员兼任，但交付物仍分开验收。

| 责任线 | 主要职责 | 核心交付物 |
|---|---|---|
| A：项目与证据负责人 | 排期、门禁、claim register、风险决策、版本冻结 | 每日状态板、证据索引、最终审计报告 |
| B：模型与训练负责人 | Detect head、初始化、蒸馏、assignment、DDP、训练诊断 | 可训练代码、checkpoint、COCO精度报告 |
| C：部署与性能负责人 | ONNX/NCNN导出、K12+Residual解码、NEON、基准测试 | C++实现、性能原始数据、视频链路结果 |
| D：实验记录与自动化负责人 | 优化台账、配置归档、日志监控、结果汇总、失败恢复 | optimization ledger、可追溯实验包、每阶段对比报告 |

执行纪律：

- 任一性能或精度数字没有原始证据文件，不得进入论文和PPT。
- 每个实验只改变一个主要变量；配置、commit和命令必须随结果保存。
- 新方向必须由项目负责人批准；主训练启动后冻结结构。
- 长训练期间，部署、验证自动化和证据整理并行工作；不开展材料美化。
- 任何没有登记实验ID的优化不得合入正式候选，也不得作为后续贡献点宣传。

## 4. 统一实验与证据协议

### 4.1 B0基线冻结

冻结并记录：

- PyTorch、Ultralytics、ONNX、NCNN commit；
- 编译器版本、CMake参数、OpenMP和allocator配置；
- 飞腾CPU型号、核心数、频率策略、CPU亲和性、线程数；
- 模型、数据集、测试视频和二进制文件SHA-256；
- 输入尺寸640、FP32、8线程、packing开启；
- warmup、测量帧数、重复次数和统计方法。

### 4.2 四条固定测量链

| 测量链 | 用途 | 必须输出 |
|---|---|---|
| Accuracy | COCO val2017 full | mAP50-95、mAP50、AP50/75、AP_S/M/L、类别级异常 |
| Model-only | 隔离NCNN网络执行 | mean、p50、p95、标准差、FPS |
| Model+tail | 主性能结论 | inference、decode、NMS、total、候选数 |
| Formal video | 应用与演示结论 | read/preprocess/inference/tail/draw/encode、p50/p95、FPS |

性能测试要求：

- 每个候选至少3次独立进程重启；每次先warmup，再测不少于300帧或等量tensor。
- B0和HALO交替测试，避免温度和频率漂移造成顺序偏差。
- 同时记录CPU利用率、峰值RSS、温度；如平台可读取功耗，再记录平均功耗和每帧能耗。
- 主要结论使用中位数；同时报告p95，不只报告最好一次。

### 4.3 建议证据目录

```text
finals/halo_core/
  configs/
  models/
  evidence/raw/accuracy/
  evidence/raw/model_only/
  evidence/raw/model_tail/
  evidence/raw/video/
  evidence/reports/
  experiments/configs/
  experiments/logs/
  experiments/diffs/
  scripts/
  docs/
  claim_register.csv
  reproduce.md
```

`claim_register.csv`至少包含：claim_id、主张文本、baseline文件、candidate文件、测试协议、结论、材料引用位置和审核状态。

### 4.4 强制优化台账

每一项优化开始前先登记，结束后再填写结果。台账字段至少包括：

| 字段 | 内容 |
|---|---|
| experiment_id | 唯一编号，如HC-S1、HC-T2、HC-D3 |
| hypothesis | 为什么该改动可能改善精度或性能 |
| changed_variable | 本次唯一主要变量 |
| baseline | 对照实验ID、权重hash和结果文件 |
| candidate | 候选commit、配置文件和权重hash |
| protocol | 数据集、seed、epoch、batch、线程、测量链 |
| result | 精度、延迟、显存/内存、吞吐和误差 |
| delta | candidate相对baseline的绝对和相对变化 |
| decision | KEEP、HOLD、DROP |
| evidence | 日志、JSON、CSV、图表和代码diff路径 |

强制规则：

- 配置文件必须在实验启动前保存，不能只依赖命令历史。
- 每次修改前后保存Git commit或最小patch；工作树未记录时不得开始下一实验。
- 训练失败也要登记失败位置、最后稳定checkpoint和原因。
- 最终贡献只来自嵌套对照或同一golden tensor上的部署对照，不能用不同训练时长、不同线程或不同输入混比。
- 每6小时生成一次《HALO-Core优化增量表》，确保即使后续实验失败，也保留已经量化的贡献。

贡献计算固定为：

- 精度增量：`ΔAP = AP_candidate - AP_baseline`；
- 延迟增量：`Δms = ms_candidate - ms_baseline`；
- 加速比：`speedup = ms_baseline / ms_candidate`；
- 每项训练优化分别计算`A2-A1、A3-A2……A8-A7`；
- 每项部署优化分别计算`D1-D0、D2-D1……D5-D4`；
- 同时保留累计收益`A8-A1`和`D5-D0`，形成两张瀑布表。

主训练epoch轨迹只能说明完整方案的收敛过程，不能替代A1-A8的单变量贡献分析。

## 5. 48小时集中攻坚总表

| 阶段 | 时间 | GPU安排 | 主任务 | 阶段出口 |
|---|---|---|---|---|
| Gate-0 基线与记录体系 | H0-H2 | 暂不启动长训练 | 冻结B0、协议、目录、实验ID和四卡状态 | Gate-0 PASS |
| Stage-0 代码数值闭环 | H2-H8 | 单卡冒烟；空闲卡跑单测/基线 | HALO head、residual、投影、loss、assignment、导出契约 | 全部正确性测试通过 |
| 快速嵌套消融 | H8-H12 | 4张卡运行两波同协议短实验 | 逐项量化结构、初始化、residual、OLD、VLR、assignment、EXP和FEAT的早期贡献 | Gate-1选择正式配置 |
| 四卡主训练 | H12-H40 | 4卡DDP独占 | 目标100 epoch；按吞吐压缩调度；epoch20/50门禁 | HALO-Core主候选产生 |
| 飞腾部署攻坚 | H8-H44 | 不占GPU；与主训练并行 | reference→筛选→融合→NEON逐项对照 | model+tail候选通过 |
| 最终验证与冻结 | H40-H48 | 4卡拆分做COCO验证/导出复核 | full COCO、飞腾三链路、决策和证据归档 | 最终候选或诚实回退冻结 |

时间预算原则：

- 100 epoch在四卡聚合吞吐120/160 image/s时约需27.4/20.5小时，因此H12-H40预留28小时。
- H0后30分钟内完成单卡吞吐测量；H10前完成四卡1000 step实测。
- 四卡聚合吞吐低于120 image/s时，先排查数据加载、vGPU共享和NCCL；若H12仍未恢复，则用实测吞吐计算48小时内可完成的最大epoch，并保证最后8小时用于验证和冻结。
- 任何实验不得挤占H40-H48的最终验证窗口。

## 6. Gate-0：基线与治理冻结（H0-H2）

### 任务

- [ ] 建立 HALO-Core 独立开发分支和版本标签规则。
- [ ] 重测 B0 的 Accuracy、Model-only、Model+tail、Formal video 四条链。
- [ ] 固定8线程和packing开启，不再使用packing关闭结果作为正式基线。
- [ ] 修复4线程wrapper与8线程native混比问题。
- [ ] 保存NCNN 20240410准确commit、构建命令和二进制hash。
- [ ] 建立claim register并登记初赛全部现存主张。
- [ ] 将203.47、293.33、约280、36.95和约41 ms分别标注测试链，禁止混算。
- [ ] 清点缺失的baseline、视频、Winograd、YUV和R7D2原始证据。

### 验收

- B0 COCO结果与当前0.390315的偏差≤0.001 AP，超出则必须解释环境差异。
- 三次独立Model+tail结果的变异系数建议≤3%。
- 每个主数字均有JSON/CSV、命令、环境和hash。
- 形成一页《统一测量协议》，后续材料直接引用。

## 7. Stage-0：代码与数值闭环（H2-H8）

优先复用现有 `src/training/d3_per_level_regmax_distill.py`、`d3_per_level_strong_recovery.py`、`src/export_ncnn/export_d3_per_level.py`、`src/ncnn/yolo_tail_decode.*` 和 `ncnn_tensor_e2e.cpp`，不要另起一套彼此不兼容的框架。

### 模型结构

- [ ] 固定P3/P4/P5为K12/W40、K12/W48、K16/W64。
- [ ] P3/P4新增4通道bounded residual，最后一层权重和bias置零。
- [ ] residual=0时，输出必须退化为纯K12解码。
- [ ] 分类头、backbone、neck结构保持不变。

### 初始化与训练逻辑

- [ ] 实现BN scale×激活方差的通道重要性评分。
- [ ] 同步裁剪回归塔相邻卷积输入/输出维度，禁止partial slice。
- [ ] 实现GT正样本、教师正样本、VLR和少量高质量候选组成的蒸馏mask。
- [ ] 实现K16→K12质量守恒CDF投影。
- [ ] 实现OLD、expected-distance和residual监督。
- [ ] 实现teacher→mixed→student assignment调度。

### Stage-0验收

- P3/P4/P5 shape与设计一致。
- CDF投影概率和误差≤1e-6。
- residual=0参考解码最大绝对误差≤1e-6。
- PyTorch、ONNX、NCNN输出契约一致。
- 100张图像上Python/C++解码平均IoU≥0.99、类别不匹配为0。
- COCO8训练、反向传播、AMP和DDP均无NaN/Inf。

任何一项未通过，不得进入正式训练。

## 8. 快速消融与四卡主训练（H6-H40）

### vGPU/DDP预检

- [ ] 1卡、2卡、4卡各运行1000 step。
- [ ] 记录吞吐、GPU利用率、显存、通信占比、NCCL和P2P状态。
- [ ] 4卡扩展效率≥0.65时采用4卡DDP；否则2卡主训练，另2卡用于验证、导出和救援准备。
- [ ] 优先global batch 64；batch 96仅在吞吐确有提升且优化行为稳定时启用。

预检安排在H6-H8，优先使用已知可运行的B0训练路径，和最后一批CPU数值单测并行。预检最长2小时；达到稳定训练条件后立即结束，不为了追求极限吞吐反复调参。

### 四卡并行快速消融（H8-H12）

使用固定10,000张train子集、固定1,000张val子集、固定seed、固定单卡batch和固定3 epoch。四张卡运行两波嵌套配置，每相邻实验只新增一个主要变量：

| 波次 | GPU | 实验ID | 相比前一实验唯一新增项 | 量化目的 |
|---|---|---|---|---|
| Wave-1 | GPU0 | HC-A1 | 紧凑结构，普通slice，无residual | 紧凑结构原始精度代价 |
| Wave-1 | GPU1 | HC-A2 | 通道重要性初始化 | 初始化恢复贡献 |
| Wave-1 | GPU2 | HC-A3 | bounded residual及其监督 | 亚bin恢复贡献 |
| Wave-1 | GPU3 | HC-A4 | CDF投影与OLD | 有序分布蒸馏贡献 |
| Wave-2 | GPU0 | HC-A5 | VLR/正样本蒸馏mask | 去背景噪声贡献 |
| Wave-2 | GPU1 | HC-A6 | teacher→mixed assignment | 分配稳定性贡献 |
| Wave-2 | GPU2 | HC-A7 | expected-distance辅助损失 | 期望距离辅助贡献 |
| Wave-2 | GPU3 | HC-A8 | FEAT adapter与早期特征恢复 | 完整HALO训练配置 |

Wave-1硬截止H10，Wave-2硬截止H11:30，H11:30-H12完成Gate-1。两波只用于量化早期收敛趋势和选择主训练配置，不冒充最终COCO full消融。八组必须使用相同样本顺序和评估子集，结束后立即形成逐项增量表。若某一项造成NaN或明显退化，主训练从最后一个KEEP配置启动，而不是机械使用HC-A8。

### 训练阶段

| 阶段 | epoch | 关键设置 | 通过条件 |
|---|---:|---|---|
| 稳定化 | 1-5 | 冻结backbone/neck/分类头；teacher assignment 100%；温和增强 | loss稳定、residual不发散、趋势不劣于Gate-1选定配置 |
| 主恢复 | 6-40 | 解冻neck末段和Detect；teacher比例1.0→0.3 | epoch20 mAP≥0.375 |
| 联合精修 | 41-90 | 全模型解冻；assignment 0.3→0；蒸馏衰减 | epoch50 mAP≥0.384，并完成首次飞腾导出 |
| 部署适应 | 91-100 | 关闭Mosaic和teacher assignment；固定640 | 生成EMA与普通best两个候选 |

主训练epoch预算按H12-H40的28小时硬上限计算：

`E_budget = min(100, floor(28 × 3600 × 四卡实测image/s ÷ 118287))`

- `E_budget=100`：执行原100 epoch阶段划分。
- `80≤E_budget<100`：稳定化仍为5 epoch；主恢复结束点改为`0.40×E_budget`，联合精修结束点改为`0.90×E_budget`，最后10%用于部署适应。
- `E_budget<80`：路线标记HOLD；仍完成可达到的最大训练和验证，但不得宣称已完成充分训练。H12后不再用调整batch、workers等方式消耗主训练窗口。

### 中途决策

- Epoch 5失败：只修实现、初始化或loss尺度，不改结构。
- Epoch 20低于0.370：暂停长训，检查assignment、通道初始化、CDF投影和residual target；修复后从最近稳定点继续。
- Epoch 20为0.370-0.375：允许继续，但增加一次epoch 35 subset复查。
- Epoch 50低于0.380：判定精度恢复风险高，提前准备Safe；不得增加新蒸馏模块。
- Epoch 50达到0.384：结构冻结，后续只调整既定权重衰减和学习率。
- 保存epoch 5/20/40/50/90/100、EMA best和普通best，并记录配置hash。
- Epoch 50预计最迟在H28左右完成。若mAP低于0.380，立即终止主线后半程并在剩余训练窗口启动Safe；禁止等到H40才决策。
- 100 epoch预计最迟H40结束；若吞吐不足，优先保留部署适应阶段和最终验证时间，不允许越过H40继续占用四卡。

## 9. 飞腾部署攻坚（H8-H44，与训练并行）

### 参考路径

- [ ] 先实现标量 `decode_k12_residual_reference`，作为正确性金标准。
- [ ] 在当前tail框架中接入K12/K12/K16三层契约。
- [ ] 实现分类优先筛选、confidence gate和streaming top-k。
- [ ] 只有候选进入DFL+residual，禁止生成完整中间softmax tensor。

### 融合与NEON

- [ ] 实现 `decode_k12_residual_neon`：max、exp、sum、expectation、局部bin width、residual和距离恢复单遍融合。
- [ ] 比较“单anchor 3×4 lane”和“4 anchor同bin”两种布局，只保留内存连续且实测更优的一种。
- [ ] fast-exp只能在误差门禁通过后启用，并单独报告参考exp与fast-exp结果。
- [ ] 保留标量回退，便于调试和非AArch64构建。

### 验收

- 单元级：标量与NEON最大误差满足既定容差。
- 检测级：100张图像平均IoU≥0.99、类别不匹配为0、候选保留率满足精度门禁。
- 性能级：分别记录model-only、tail-only、model+tail，不能用微基准代替端到端结论。

部署优化必须按以下顺序留档，不允许只保存最终NEON版本：

| 实验ID | 对照 | 唯一新增优化 |
|---|---|---|
| HC-D0 | B0标准tail | 基线 |
| HC-D1 | HC-D0 | K12/K12/K16标量reference |
| HC-D2 | HC-D1 | 分类优先筛选与streaming top-k |
| HC-D3 | HC-D2 | K12 softmax/expectation/residual单遍融合 |
| HC-D4 | HC-D3 | NEON实现 |
| HC-D5 | HC-D4 | fast-exp，仅在精度门禁通过时保留 |

每一级都在同一批golden tensor、同一线程和同一二进制构建协议下测量tail-only与model+tail，形成逐级增量瀑布表。

## 10. 最终验证、回退与冻结（H40-H48）

### 最终验证矩阵

| 候选 | COCO full | model-only | model+tail | 三段视频 | 30分钟稳定性 |
|---|---|---|---|---|---|
| B0-Y11N-640 | 必测 | 必测 | 必测 | 必测 | 必测 |
| HALO-Core-640 EMA | 必测 | 必测 | 必测 | 必测 | 必测 |
| HALO-Core-640 best | 必测 | 达标候选再测 | 达标候选再测 | 达标候选再测 | 最终候选再测 |
| HALO-Core-Safe | 仅在H28前触发且训练完成时 | 同左 | 同左 | 同左 | 最终候选再测 |

### 决策树

1. 精度和性能均达必达线：冻结HALO-Core为正式方案。
2. 精度达标、性能不达标：禁止重新训练；只处理输出布局、候选筛选和融合解码。
3. 性能达标、精度不达标：仅当Epoch 50/H28门禁已触发时启动Safe；H40后不再开启新训练。
4. 两者均不达标：停止扩散，正式演示回退到稳定B0；HALO-Core作为研究原型，只报告已经验证的阶段结论。
5. 达冲奖线：停止新增实验，把资源转向材料、应用指标和答辩。

最终候选冻结后，模型、源码、二进制、配置和证据全部打tag，禁止无记录修改。

## 11. 48小时内的贡献量化方案

采用“八项短训练嵌套消融 + 单次主训练检查点 + 飞腾部署逐级消融”三层证据，不做多条100 epoch训练：

| 编号 | 配置 | 回答的问题 |
|---|---|---|
| A0 | B0 K16/W64 | 公平基线 |
| A1 | 短训：紧凑结构+普通slice，无residual | 层级异构压缩的早期精度代价 |
| A2 | 短训：A1+通道重要性初始化 | 初始化的恢复贡献 |
| A3 | 短训：A2+bounded residual | 亚bin恢复贡献 |
| A4 | 短训：A3+CDF投影/OLD | 有序定位蒸馏贡献 |
| A5 | 短训：A4+VLR/正样本mask | 蒸馏区域筛选贡献 |
| A6 | 短训：A5+teacher assignment调度 | 训练早期分配贡献 |
| A7 | 短训：A6+expected-distance | 辅助距离损失贡献 |
| A8 | 短训：A7+FEAT恢复 | 完整HALO训练配置 |
| D0-D5 | 同一HALO权重逐级部署 | 筛选、融合、NEON和fast-exp的性能贡献 |

最终只对B0与完整HALO候选做COCO full。A1-A8必须注明“固定10k/1k子集、3 epoch早期趋势”，不能把短训差值写成最终AP贡献；D0-D5可以作为正式端到端部署消融。

## 12. 应用价值补强（48小时候选冻结后）

在最终候选上新增一个轻量部署画像：

- 1路1080p视频：FPS、p50/p95、CPU利用率、RSS、30分钟温度稳定性。
- 如算力允许，再做2路并发；不能稳定则如实报告容量上限。
- 平台能读取功耗时，报告平均功耗和每帧能耗；不能读取时不估算。
- 明确“无需GPU/NPU、FP32、640输入”的适用场景与限制。

## 13. 论文、PPT、视频与复现包（当前暂停）

本节在48小时HALO-Core候选冻结后才启动。当前只记录待办，不进行排版、美化、视频剪辑或答辩稿编写。

### 论文

- 增加相关工作：GFL/DFL、Localization Distillation、检测器结构压缩、ARM/NCNN部署。
- 将创新边界写成“层级容量分配 + bounded residual + ordered distillation + 飞腾融合部署”的组合创新。
- 增加统一测试协议、统计波动、硬件环境和公平对照表。
- 区分结构理论MAC、微基准和真实E2E结果。
- 只引用claim register中审核通过的数字。

### 12页PPT建议结构

1. 一句话问题、结果和平台；
2. 为什么统一回归容量浪费飞腾CPU；
3. B0公平基线与统一测量协议；
4. HALO-Core层级异构结构；
5. bounded residual；
6. OLD与教师引导精度恢复；
7. K12+Residual融合NEON部署；
8. COCO full精度；
9. model+tail与p95性能；
10. 最小消融、失败路线和边界；
11. 真实视频、资源占用和应用价值；
12. 贡献总结、复现二维码和演示入口。

### 演示视频

- 开头10秒展示同一帧、同一检测结果的质量一致性。
- 再展示同源视频吞吐对比，明确左右帧序号不同是吞吐差异，不是同步画面。
- 固定显示模型、640、FP32、8线程、飞腾CPU、p50/p95/FPS。
- 三段公开视频分别保留原始结果JSON，不只保存合成视频。

### 复现包

- 根目录提供一键构建、B0复测、HALO复测和视频演示命令。
- 消除 `/home/thtf` 等硬编码，改为参数或配置文件。
- 固定Python依赖、NCNN commit、编译器和数据准备说明。
- 在干净环境完成一次从模型到JSON/视频的复现演练。

## 14. 风险登记表

| 风险 | 触发信号 | 应对 |
|---|---|---|
| 精度恢复失败 | epoch20<0.370或epoch50<0.380 | 优先修assignment/初始化/投影；最终只启用Safe |
| HALO结构无真实加速 | model-only下降但model+tail<1.08× | 分解输出搬运、decode和候选数；只优化融合路径 |
| vGPU扩展差 | 四卡效率<0.65 | 两卡主训，另两卡验证/导出/救援 |
| ONNX/NCNN不一致 | shape错误或IoU<0.99 | 使用标准算子、golden tensor和标量参考解码逐层定位 |
| NEON快但误差大 | AP75/AP_S下降或一致性失败 | 回退参考exp/标量residual，保留正确性优先 |
| 证据再次缺失 | 材料数字找不到原始文件 | claim状态直接标红，禁止进入最终材料 |
| 时间不足 | H40仍未形成可验证候选 | 立即停止训练，冻结最好checkpoint，完成验证和证据，不挤占H40-H48 |
| 优化贡献不可量化 | 改动未登记或一次改变多个变量 | 拒绝合入；恢复到最近有实验ID的commit重新测试 |

## 15. 48小时战时节奏与状态汇报

- H0、H6、H12、H24、H28、H40、H44、H48进行固定Gate同步，每次不超过15分钟。
- 每2小时检查训练进度、GPU状态和磁盘；只有异常才中断训练负责人。
- 每6小时保存优化增量表、日志、配置、commit、原始结果和环境快照。
- 每个阶段结束：只输出“PASS、HOLD、FAIL”三种状态，并记录下一步；不凭主观感觉继续。
- 48小时内不做材料同步，只维护claim register和材料待办列表。

每日状态模板：

```text
日期/阶段：
昨日完成：
今日必交付：
当前指标：accuracy / model-only / model+tail / video
门禁状态：PASS / HOLD / FAIL
阻塞与负责人：
新增证据文件：
决策与原因：
```

## 16. 48小时攻坚完成定义

48小时HALO-Core实验窗口只有同时满足以下条件才算完成：

- [ ] 最终模型达到明确的必达线，或已按决策树诚实回退。
- [ ] COCO full、model-only、model+tail和正式视频均有原始证据。
- [ ] 所有加速比来自公平、同口径对照。
- [ ] ONNX/NCNN/C++解码一致性通过。
- [ ] clean-machine一键复现通过，无绝对路径依赖。
- [ ] HC-A1至HC-A8短训消融和HC-D0至HC-D5部署消融均有优化记录；不适用项有明确原因。
- [ ] 最终候选commit、配置、权重、导出模型和原始结果完成冻结。

论文、PPT、视频、展架、复现包美化和答辩彩排不属于当前48小时完成条件，在候选冻结后进入下一阶段。

## 17. H0-H2必须完成的十项启动工作

1. 指定A/B/C/D四条实验责任线负责人并建立48小时联络机制。
2. 建立HALO-Core分支、证据目录、optimization ledger和claim register。
3. 冻结NCNN 20240410准确commit和构建参数。
4. 用8线程、packing开启重测B0四条链。
5. 统一并解释初赛所有毫秒和FPS口径。
6. 确认四张vGPU的真实拓扑和扩展效率。
7. 固定HALO结构，不再搜索新RegMax或tower width。
8. 完成输出shape、residual=0和CDF质量守恒单测。
9. 建立Python/C++ golden tensor一致性测试。
10. 召开Gate-0评审；未通过时禁止启动快速消融和长训练。
