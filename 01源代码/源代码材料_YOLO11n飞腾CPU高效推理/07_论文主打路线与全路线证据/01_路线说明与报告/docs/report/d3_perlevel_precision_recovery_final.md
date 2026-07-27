# D3 Per-Level Precision Recovery Final Report

Updated: 2026-06-15

## Decision

Current deliverable winner:

`d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5` + `perlevel_tail_fast`

This branch is promoted as the current direction-three main innovation branch because it is the only candidate that improves full COCO accuracy over the frozen per-level DetectCal baseline while also passing the Phytium native multi-tail deployment gate.

The 0.37+ mAP50-95 stretch target was not reached in this round. The best full COCO result improves the frozen baseline from `0.356503` to `0.357656` mAP50-95. This is a small but reproducible gain. Larger recovery now requires a new training objective or architecture-side change, not more of the same low-disturb KD.

## Accuracy Summary

| Candidate | Method | COCO500 mAP50-95 | COCO1000 mAP50-95 | Full COCO mAP50 | Full COCO mAP50-95 | Decision |
|---|---|---:|---:|---:|---:|---|
| `detectcal_m10000_e6` | frozen baseline | 0.392273 | 0.390681 | 0.516141 | 0.356503 | baseline |
| `v2_clscal_lr1e5` | class-head KD, 2k | 0.393195 | 0.392058 | - | - | not full-run |
| `v2_clscal_lr3e5` | class-head KD, 2k | 0.393270 | 0.392703 | 0.516134 | 0.356831 | hold |
| `v2_boxcal_lr5e6` | box-head KD, 2k | 0.392287 | 0.390983 | - | - | hold |
| `v2_boxcal_lr1e5` | box-head KD, 2k | 0.391932 | 0.390360 | - | - | reject |
| `v2_jointcal_lr5e6` | detect-head low-disturb KD, 2k | 0.393665 | 0.393097 | 0.517374 | 0.357656 | promote |
| `v3_joint10k_lr3e6` | detect-head KD, 10k | 0.393199 | 0.392249 | - | - | no full-run |
| `v4_supcal10k_lr1e5_f10` | supervised label fine-tune, 10k | 0.338516 | 0.324263 | - | - | reject |
| `v5_clscal10k_lr1e5_fromv2` | class-head KD, 10k from v2 | 0.391985 | 0.390896 | - | - | reject |

## Best Branch Accuracy Gain

| Metric | Frozen DetectCal | Best recovered branch | Absolute gain |
|---|---:|---:|---:|
| COCO500 mAP50-95 | 0.392273 | 0.393665 | +0.001392 |
| COCO1000 mAP50-95 | 0.390681 | 0.393097 | +0.002416 |
| Full COCO mAP50 | 0.516141 | 0.517374 | +0.001232 |
| Full COCO mAP50-95 | 0.356503 | 0.357656 | +0.001153 |

## Phytium Deployment Gate

The promoted branch was exported to NCNN and tested on the Phytium CPU with per-level native tail decode:

| Gate | out0 baseline | perlevel multi-tail | Gain / result |
|---|---:|---:|---:|
| Prediction count | 191 | 191 | identical |
| Matched predictions | - | 191 / 191 | 100% |
| Mean matched IoU | - | 0.980499 | pass |
| Min matched IoU | - | 0.948550 | pass |
| Score MAE | - | 0.000137 | pass |
| Class mismatch | - | 0 | pass |
| Tensor E2E total | 27.4173 ms/img | 25.2381 ms/img | 7.95% faster |
| Tensor E2E FPS | 36.4734 | 39.6226 | +8.63% |
| Video E2E total | 37.9189 ms/frame | 35.9607 ms/frame | 5.16% faster |
| Video E2E FPS | 26.3721 | 27.8081 | +5.45% |

## Technical Interpretation

The useful recovery signal came from a small joint KD update on the detect head. Pure box-head calibration did not help; it tends to disturb localization more than it recovers. Pure class-head calibration can improve subset scores, but the full COCO gain is weaker than joint calibration.

The 10k KD extension did not improve over the 2k low-disturb branch. This suggests the current KD loss is already near its local optimum and additional images do not fix the remaining gap.

Direct supervised fine-tune on labels is unsafe for this per-level RegMax branch under the current loss patch. Even with `lr0=1e-5`, frozen early layers, and only 5 epochs, COCO1000 mAP50-95 dropped from the 0.39 range to `0.324263`. This branch should not be used unless the supervised loss is redesigned.

## Artifacts

Accuracy:

- Baseline full COCO: `results/json/d3_goal_val_d3_structure_pl_i_all12_12_12_calib_detectcal_m10000_e6_cocofull.json`
- Promoted full COCO: `results/json/d3_goal_val_d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5_cocofull.json`
- V2 validation matrix: `results/raw_csv/d3_perlevel_recovery_v2_val.csv`
- V3 validation: `results/raw_csv/d3_perlevel_recovery_v3_val.csv`
- V4 validation: `results/raw_csv/d3_perlevel_recovery_v4_val.csv`
- V5 validation: `results/raw_csv/d3_perlevel_recovery_v5_val.csv`

Deployment:

- Export report: `results/json/d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5_img576_export.json`
- Consistency: `results/json/d3_recovery_v2_joint_perlevel_tail_consistency.json`
- Tensor out0: `results/json/d3_recovery_v2_joint_tail_gate_out0_tensor_e2e.json`
- Tensor multi-tail: `results/json/d3_recovery_v2_joint_tail_gate_multitail_tensor_e2e.json`
- Video out0: `results/json/d3_recovery_v2_joint_tail_gate_out0_video_e2e_100f.json`
- Video multi-tail: `results/json/d3_recovery_v2_joint_tail_gate_multitail_video_e2e_100f.json`

## Final Main-Branch Rule

Use the promoted branch for direction three deliverables:

1. Model checkpoint: `outputs/d3_per_level_regmax/d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5/weights/best_distill.pt`
2. NCNN export: `models/ncnn/d3/d3_perlevel_recovery_v2_jointcal_v2_lr5e6_m2000_e5_img576_ncnn_model`
3. Native decode: `perlevel_tail_fast`
4. Per-level centers: P3 `0..11`, P4/P5 `linspace(0,15,12)`
5. Final claim: modest accuracy recovery plus verified Phytium E2E speedup through training-export-tail-decode consistency.

## Next Research Opening

The next route to 0.37+ should not repeat low-disturb KD or ordinary supervised fine-tune. The evidence points to three better options:

1. Redesign supervised loss for per-level RegMax so label training decodes with the same per-level centers used by export and native tail.
2. Add AP-aware or IoU-bin-aware calibration focused on AP75/AP90 and medium/large boxes, where the remaining gap is likely concentrated.
3. Move recovery into the architecture: keep the per-level tail speed path, but increase only the most accuracy-sensitive level/head capacity instead of trying to recover everything by calibration.

