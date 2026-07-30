# HC-CV44 完整视频 R3：字段映射审计（零重跑）

- R1 保留：`FAIL / DROP_VIDEO_CONV2_SHAPE_FIRST`
- R2：`INVALID`（缺少显式 runner 输入，决策前退出）
- R3 决策：`KEEP_VIDEO_CONV2_SHAPE_FIRST`
- 新视频运行：`0`；新计时样本：`0`
- 唯一修正：不存在的 HC40 旧字段 → HC44 的 exact + trace 两个真实门
- 加权推理节省：`0.705737 ms`，加速 `1.026459x`
- 完整管线加速：`1.014000x`；25,794 帧；三场均 3/3

所有 R1 文件和 stage runner 先通过冻结 SHA-256；任何哈希或断言不符，R3 都会在生成决策前退出。
