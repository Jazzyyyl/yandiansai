# FastSiLU PWL10 NCNN Source-Level Experiment

Generated: 2026-06-16

## 1. Purpose

This experiment tests whether a Phytium-oriented source-level NCNN activation
patch can turn the isolated SiLU microbench speedup into a model-level E2E
speedup.

The candidate is `FastSiLU-PWL10`:

```text
sigmoid(x) approximated by 10 piecewise-linear segments over [-6, 6]
SiLU(x) = x * sigmoid_approx(x)
NCNN activation_type = 9
```

The patch adds:

- `src/ncnn/patch_ncnn_fastsilu_pwl10.py`
- `src/analysis/rewrite_ncnn_conv_pwl10.py`
- `scripts/154_run_fastsilu_pwl10.sh`

## 2. Isolated Activation Microbench

Source reports:

- `docs/report/silu_activation_neon_microbench.md`
- `docs/report/silu_activation_neon_microbench_uniform.md`
- `docs/report/silu_activation_neon_microbench_normal.md`

`pwl10_neon` passed the isolated activation gate:

| Distribution | exact SiLU scalar | PWL10 NEON | Speedup | p99 abs error | Cosine |
|---|---:|---:|---:|---:|---:|
| activation_like | 7.879710 ms | 4.161940 ms | 1.8933x | 0.018177 | 0.999977 |
| uniform | 7.846490 ms | 4.160090 ms | 1.8861x | 0.018552 | 0.999995 |
| normal | 7.980470 ms | 4.162570 ms | 1.9172x | 0.018567 | 0.999964 |

Interpretation:

```text
The math kernel itself is valid as a microbench candidate.
The remaining question is whether NCNN Conv+activation integration exposes the
same speedup at model level.
```

## 3. NCNN Source Patch And Rewrite

Patch:

```text
/home/thtf/opt/ncnn_20240410/src/layer/fused_activation.h
/home/thtf/opt/ncnn_20240410/src/layer/arm/arm_activation.h
```

Rewrite rule:

```text
safe Conv -> Swish pair
  -> remove Swish layer
  -> set Convolution param 9=9
  -> use activation_type=9 PWL10 in NCNN
```

Safe rewrite only fuses pairs where:

1. `Conv` is immediately followed by `Swish`.
2. The `Conv` output has exactly one consumer.
3. The `Swish` layer has one input and one output.
4. The `Conv` does not already carry activation param `9`.

Fused counts:

| Variant | Fused Conv+Swish pairs |
|---|---:|
| `top4` | 4 |
| `top12` | 12 |
| `all` | 71 |

## 4. Phytium Native Tensor E2E Result

Command family:

```bash
bash scripts/154_run_fastsilu_pwl10.sh
```

Stable run settings:

```text
input samples = 100
runs = 3
measurements = 300
threads = 8
packing = 1
imgsz = 640
```

Source JSON files:

- `results/json/fastsilu_pwl10_baseline_native_e2e_100f.json`
- `results/json/fastsilu_pwl10_top4_native_e2e_100f.json`
- `results/json/fastsilu_pwl10_top12_native_e2e_100f.json`
- `results/json/fastsilu_pwl10_all_native_e2e_100f.json`

| Variant | Fused pairs | Inference ms | Decode ms | Post ms | Total ms | FPS | Speedup vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0 | 35.7095 | 0.8572 | 0.8590 | 36.5685 | 27.3459 | 1.0000x |
| `top4` | 4 | 35.7937 | 0.8817 | 0.8836 | 36.6772 | 27.2649 | 0.9970x |
| `top12` | 12 | 35.6691 | 0.7778 | 0.7795 | 36.4486 | 27.4359 | 1.0033x |
| `all` | 71 | 35.5641 | 0.9558 | 0.9576 | 36.5218 | 27.3809 | 1.0013x |

## 5. Decision

Model-level promotion gate:

```text
native tensor E2E speedup >= 3%
then run COCO subset/full accuracy gate
```

Result:

```text
PWL10 does not pass the model-level speed gate.
Best observed E2E speedup is only 1.0033x for top12.
```

Decision:

```text
Do not promote FastSiLU-PWL10 into the mainline.
Keep it as a documented NCNN source-level negative result.
```

## 6. Technical Interpretation

The isolated PWL10 NEON kernel is faster than exact scalar SiLU, but the model
does not expose a meaningful E2E gain. Likely reasons:

1. NCNN's existing ARM Conv/activation path is already highly optimized.
2. SiLU activation is fused into convolution loops where memory traffic and
   convolution arithmetic dominate the activation approximation cost.
3. Removing standalone `Swish` layers helps graph overhead only slightly.
4. PWL10 uses multiple interval masks/selects; even though it is vectorized, it
   is not cheap enough inside the already optimized Conv path.
5. The model-level timing noise is larger than the observed 0.1%-0.3% changes.

This is a useful engineering result:

```text
NCNN source-level activation replacement is feasible and compilable on Phytium,
but activation approximation is not currently the profitable bottleneck.
```

## 7. Next Action

Do not spend more time on graph-level SiLU approximation unless a later profiler
shows activation as a large standalone bottleneck.

If this direction is revisited, use one of these stronger hooks:

1. NCNN internal profiling proving activation consumes >= 5% of model time.
2. A training-aware activation replacement where the model is fine-tuned with
   the approximation.
3. A Conv kernel rewrite that removes activation overhead without adding many
   compare/select masks.


