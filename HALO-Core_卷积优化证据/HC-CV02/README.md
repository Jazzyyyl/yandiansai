# HC-CV02：1×1 FP16 微内核归因筛选

- 父版本：`HC-CV00`
- 唯一变量：lane-FMA 与双输出 pack 复用的 2×2 归因
- 协议：7 个真实形状、8 线程、30 次预热、500 次计时、5 次重启、正反序交替
- 正确性：全部候选 bit-exact
- 结论：**lane-FMA DROP；双输出 pack 仅提升精确形状后进入下一阶段**

lane-FMA 在全部七个形状均回退，速度比为 0.5986～0.9015。双输出 pack 在 `160×160, 48→64` 和 `80×80, 256→64` 分别达到 1.2235×、1.2763×，其余形状不盲目推广。

证据：`attribution_report.json`、`attribution_manifest.txt`、初筛 `screen_v1_report.json`。
