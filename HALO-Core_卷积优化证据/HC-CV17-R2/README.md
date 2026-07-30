# HC-CV17 上游隔离补丁 R2 清洁复核

- decision: **KEEP_UPSTREAM**
- byte-identical: `True`
- base: `28.967514 ms`, CV `0.825%`
- isolated: `28.721300 ms`, CV `0.350%`
- paired mean/median save: `0.246214` / `0.111500 ms`, wins `6/7`

R1 因控制组波动超门槛，只保留历史记录；R2 决定是否进入最终底座。该项始终标记为 upstream。
