# 最终模型 Phytium PMU 结果

| arm | cycles/input | instructions/input | IPC | cache miss rate | context switches |
|---|---:|---:|---:|---:|---:|
| stock | 431226157 | 551251096 | 1.2783 | 3.801% | 544192 |
| flags00 | 403726179 | 647199057 | 1.6031 | 3.438% | 528396 |
| flags10 | 400393428 | 647771741 | 1.6178 | 3.460% | 528382 |
| flags11 | 396646137 | 648329632 | 1.6345 | 3.468% | 527119 |

## 相邻变化

| comparison | cycles | instructions | IPC | miss rate |
|---|---:|---:|---:|---:|
| stock_to_cumulative_flags00 | -6.377% | +17.405% | +25.403% | -9.532% |
| flags00_to_hc39 | -0.825% | +0.088% | +0.922% | +0.625% |
| hc39_to_hc39_hc44 | -0.936% | +0.086% | +1.032% | +0.236% |
| stock_to_final | -8.019% | +17.611% | +27.864% | -8.751% |
