# HC-CV17 上游差分 R1

- isolated 20240820 `ldr/str` patch：**KEEP_UPSTREAM**
- full 20260526 rebase：**DROP_REBASE_OR_BUILD**（REBASE_FAILED）

## Uninstrumented 100-tensor results

| Variant | Mean ms | CV | Paired save vs base | Wins | Decision |
|---|---:|---:|---:|---:|---|
| base | 29.561600 | 2.768% | — | — | frozen parent |
| isolated | 28.906000 | 0.293% | 0.655600 ms | 4/5 | KEEP_UPSTREAM |

## Correctness

- isolated byte-identical：`True`
- full route unavailable：`error: 打补丁失败：src/layer/arm/neon_mathfun_fp16s.h:208 回落到三方合并... 应用补丁到 'src/layer/arm/neon_mathfun_fp16s.h' 存在冲突。 U src/layer/arm/neon_mathfun_fp16s.h `

所有本项收益都标记为 upstream，不计入 HALO-Core 自研贡献。
