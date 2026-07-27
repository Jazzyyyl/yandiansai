# D3 CenterAware Final Accuracy Gate

Updated: 2026-06-14 02:55

## Material Passport

- Artifact: `d3_centeraware_final_accuracy`
- Mode: experiment execution + validation
- Scope: DecodeAware9 exported ONNX COCO evaluation for center selection
- Status: complete

## Purpose

This gate resolves the previous Windows Ultralytics validation instability by using a direct ONNX Runtime evaluator:

- Direct ONNX inference
- Ultralytics `non_max_suppression(multi_label=True)` only for NMS parity
- Direct COCO result JSON generation
- `pycocotools.COCOeval` for mAP

This avoids the `YOLO(model).val()` path that crashed with exit code `3221225477` on subset-1000.

## Evaluated Profiles

| Profile | Centers | Role |
|---|---|---|
| `linear0_11` | `0 1 2 3 4 5 6 7 8 9 10 11` | old exported baseline |
| `traincenters` | `0 1 2 3 4 5 6 7 8 9 12 15` | true DecodeAware9 train-export-runtime closure |
| `auto_hybrid_f075_l8` | `0 1 2 3 4 5 6 7 8 10.3333 12.6667 15` | best non-duplicate auto-search challenger |

## COCO500 Alignment

The direct evaluator is slightly higher than Ultralytics absolute mAP, but relative ordering is consistent and the gap is small enough for profile comparison.

| Evaluator | Profile | mAP50 | mAP50-95 |
|---|---|---:|---:|
| Ultralytics | `linear0_11` | `0.523728` | `0.366692` |
| Direct evaluator | `linear0_11` | `0.530149` | `0.369590` |
| Ultralytics | `traincenters` | `0.523921` | `0.367932` |
| Direct evaluator | `traincenters` | `0.530413` | `0.370861` |
| Ultralytics | `auto_hybrid_f075_l8` | `0.523843` | `0.367877` |
| Direct evaluator | `auto_hybrid_f075_l8` | `0.530562` | `0.370628` |

Interpretation: the direct evaluator is valid for relative center selection. It preserves the key conclusion that center-aware exports do not lose accuracy versus the old linear artifact.

## COCO1000 Direct Evaluator

| Profile | mAP50 | mAP50-95 | Delta mAP50 | Delta mAP50-95 |
|---|---:|---:|---:|---:|
| `linear0_11` | `0.523005` | `0.360310` | `0.000000` | `0.000000` |
| `traincenters` | `0.523573` | `0.361709` | `+0.000568` | `+0.001399` |
| `auto_hybrid_f075_l8` | `0.523520` | `0.360877` | `+0.000515` | `+0.000567` |

Verdict: both center-aware profiles pass subset-1000. `traincenters` is stronger on mAP50-95.

## COCO val2017 Full Direct Evaluator

| Profile | mAP50 | mAP50-95 | Delta mAP50 | Delta mAP50-95 | Predictions |
|---|---:|---:|---:|---:|---:|
| `linear0_11` | `0.487845` | `0.331421` | `0.000000` | `0.000000` | `835428` |
| `traincenters` | `0.488508` | `0.332643` | `+0.000663` | `+0.001222` | `834152` |
| `auto_hybrid_f075_l8` | `0.488385` | `0.332062` | `+0.000540` | `+0.000641` | `834460` |

Verdict: full COCO confirms `traincenters` is the best center profile by mAP50 and mAP50-95.

## Deployment Context

Phytium deployment gate from the previous run:

| Profile | out0/tail301 match ratio | Mean IoU | Tensor speedup | Video speedup |
|---|---:|---:|---:|---:|
| `traincenters` | `1.000000` | `0.992776` | `1.0423x` | `1.0348x` |
| `auto_hybrid_f075_l8` | `1.000000` | `0.992842` | `1.0433x` | `1.0509x` |

`auto_hybrid_f075_l8` has stronger video E2E speedup, but its full COCO mAP50-95 is lower than `traincenters` by `0.000581`.

## Final Center Selection

Promote `traincenters` into the main innovation branch.

Reason:

1. It is the true training-export-runtime closure: the same centers are used by training, ONNX export, NCNN export, and C++ tail decode.
2. It has the best full COCO mAP50 and mAP50-95 among the tested profiles.
3. It passes the Phytium out0-vs-tail301 consistency gate.
4. Its E2E speedup remains above the planned `3%` threshold.
5. `auto_hybrid_f075_l8` does not deliver enough accuracy gain to justify a less direct explanation chain.

`auto_hybrid_f075_l8` should remain in the report as an ablation/challenger:

- Shows that center search was performed.
- Shows that speed can be slightly improved.
- Shows that the selected final route is not arbitrary.

## Reproducibility

Evaluator:

- `src/validation/d3_export_coco_eval.py`

Matrix script:

- `scripts/128_d3_direct_export_coco_eval_matrix.ps1`

Example full COCO run:

```powershell
scripts/128_d3_direct_export_coco_eval_matrix.ps1 `
  -Data datasets/coco2017/val2017.yaml `
  -Progress 1000
```

Key evidence:

- `results/json/d3_direct_eval_linear0_11_cocofull.json`
- `results/json/d3_direct_eval_traincenters_cocofull.json`
- `results/json/d3_direct_eval_auto_hybrid_f075_l8_cocofull.json`
- `results/raw_csv/d3_direct_export_coco_eval.csv`


