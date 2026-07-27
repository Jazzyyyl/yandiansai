# NCNN INT8 and Mixed-Precision Exploration

Updated: 2026-06-11

## Scope

This experiment revisits INT8 through NCNN rather than the previously rejected ONNX Runtime QDQ route.

The goal is not to claim "INT8" by default. The goal is to test whether Phytium CPU, NCNN INT8 kernels, and YOLO11n can produce a speed/accuracy Pareto improvement.

## Toolchain

NCNN quantization tools were built on the Phytium machine:

- `/home/thtf/opt/ncnn_20240410/build-cpu/tools/quantize/ncnn2table`
- `/home/thtf/opt/ncnn_20240410/build-cpu/tools/quantize/ncnn2int8`

Reproducible entry:

- `scripts/45_prepare_ncnn_int8.sh`

Quantization settings:

- calibration list: `datasets/coco2017/subsets/val2017_500.txt`
- method: `kl`
- pixel: `RGB`
- mean: `[0,0,0]`
- norm: `[0.003921568627,0.003921568627,0.003921568627]`
- shape: `[640,640,3]`

## Generated Model

Smoke model:

- `models/ncnn/yolo11n_int8_ncnn_kl_calib20`

Formal baseline model:

- `models/ncnn/yolo11n_int8_ncnn_kl_calib500`
- `model.ncnn.bin`: about 2.7 MB
- `calibration.table`: generated from 500 COCO val2017 subset images

## Native Tensor E2E Speed

100 preprocessed video tensors, packing=true, threads=8, 3 runs.

| Route | Calibration | Total ms/frame | Inference ms/frame | FPS | Mean Candidates | Mean Kept | Speedup vs FP32 Native |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n NCNN FP32 native baseline | - | 36.9476 | 35.9459 | 27.0654 | 9.21 | 1.93 | 1.0000x |
| YOLO11n NCNN INT8 | 20 images | 42.5050 | 41.5650 | 23.5300 | 0.20 | 0.20 | 0.8693x |
| YOLO11n NCNN INT8 | 500 images | 42.2248 | 41.2445 | 23.6827 | 0.91 | 0.52 | 0.8750x |

## Decision

The full NCNN INT8 baseline is rejected for the current main route.

Reasons:

- It is slower than FP32 native tensor E2E on the same Phytium machine.
- It suppresses detection candidates heavily, which indicates a likely accuracy collapse before running COCO mAP.
- It does not meet the P22 continuation condition: "faster than FP32 and not catastrophically inaccurate."

Therefore, COCO subset/full validation is not run for this full-INT8 model.

## Technical Readout

The result suggests that full YOLO11n INT8 is not a free win on this CPU/runtime stack:

- The quantized model is smaller, but inference is slower.
- The detection head appears sensitive to full quantization.
- The current NCNN INT8 kernel path may not beat FP32 packing for this small model on this Phytium CPU.

## Next Direction

Do not promote full INT8.

Only continue INT8 work as a mixed-precision sensitivity experiment if time remains:

- keep detection head in FP32,
- keep first/stem layers in FP32,
- protect attention/C2PSA-like blocks,
- quantize only stable compute-heavy Conv groups,
- require native E2E speedup >= 10% before COCO subset accuracy runs.

Raw evidence:

- `results/json/ncnn_int8_prepare.json`
- `results/json/ncnn_int8_calib20_native_e2e_smoke.json`
- `results/json/ncnn_int8_calib500_native_e2e_100f.json`
- `results/raw_csv/ncnn_int8_calib500_native_e2e_100f.csv`
- `docs/report/ncnn_int8_calib500_native_e2e_100f.md`

