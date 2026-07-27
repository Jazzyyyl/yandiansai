# NCNN INT8 Viability Microbenchmark

Updated: 2026-06-11 17:32:26

## Scope

- Experiment: compare NCNN Convolution FP32 vs INT8 on YOLO11n top Conv shapes.
- `int8_float_input` includes runtime input quantization from float to int8.
- `int8_direct_input` uses pre-quantized int8 input and is the theoretical upper bound for an INT8 island.
- `pack=4` means NCNN packing layout is enabled while the benchmark input remains a normal pack1 tensor; this avoids bypassing NCNN's internal packing pipeline.
- Viability gate: at least `2` packing-enabled top Conv shapes must reach `1.15x` speedup.

## Results

| Status | Shape | Pack | GMACs | FP32 ms | INT8 float-input ms | INT8 direct-input ms | Speedup float-input | Speedup direct-input | Float Gate | Direct Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| measured | conv_9 | 1 | 0.236 | 7.6957 | 1.1870 | 0.7568 | 6.4831x | 10.1687x | pass | pass |
| measured | conv_9 | 4 | 0.236 | 2.2825 | 1.2938 | 0.7579 | 1.7641x | 3.0118x | pass | pass |
| failed | conv_14 | 1 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| failed | conv_14 | 4 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| measured | conv_4 | 1 | 0.118 | 8.5422 | 1.7751 | 0.8311 | 4.8122x | 10.2783x | pass | pass |
| measured | conv_4 | 4 | 0.118 | 2.2467 | 1.7043 | 0.8866 | 1.3183x | 2.5342x | pass | pass |
| failed | conv_24 | 1 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| failed | conv_24 | 4 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| failed | conv_8 | 1 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| measured | conv_8 | 4 | 0.079 | 3.6585 | 0.8871 | 0.3074 | 4.1239x | 11.9009x | pass | pass |
| failed | conv_13 | 1 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000x | 0.0000x | fail | fail |
| measured | conv_13 | 4 | 0.079 | 1.2696 | 0.4881 | 0.4125 | 2.6011x | 3.0777x | pass | pass |

## Failed Isolated Cases

- `conv_14` pack `1` failed in isolated child process: bench conv_14 pack1 fp32
- `conv_14` pack `4` failed in isolated child process: bench conv_14 pack4 fp32
- `conv_24` pack `1` failed in isolated child process: bench conv_24 pack1 fp32
- `conv_24` pack `4` failed in isolated child process: bench conv_24 pack4 fp32
- `conv_8` pack `1` failed in isolated child process: bench conv_8 pack1 fp32; bench conv_8 pack1 int8_float_input
- `conv_13` pack `1` failed in isolated child process: bench conv_13 pack1 fp32; bench conv_13 pack1 int8_float_input

## Decision

- Packing-enabled float-input pass count: `4`.
- Packing-enabled direct-input pass count: `4`.
- Decision: `continue_mixed_precision_search`.
- Mixed precision may continue to protected-layer search, but it still requires subset mAP gates before promotion.

## Evidence

- Raw JSON: `results/json/ncnn_conv_int8_viability.json`
- CSV: `results/raw_csv/ncnn_conv_int8_viability.csv`

