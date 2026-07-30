# HC-CV05：K 维展开与预取搜索

- 父版本：`HC-CV04`
- 唯一变量：K 展开 `{1,2}` 与权重预取 `{0,64,128,256 B}`
- K2、无软件预取：稳定形状增量 1.0250×～1.0454×；软件预取均回退
- 100 tensor 整网：31.006004 → 30.925592 ms
- 增量节省：0.080412 ms
- 正确性：bit-exact
- 结论：**K2 KEEP；软件预取 DROP**

证据见 `report.json`、`cumulative.patch`、`build_manifest.txt`。
