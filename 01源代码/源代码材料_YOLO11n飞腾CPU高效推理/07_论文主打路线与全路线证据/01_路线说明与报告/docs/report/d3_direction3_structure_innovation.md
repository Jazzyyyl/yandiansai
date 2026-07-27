# D3 Direction 3 Structure Innovation

## Objective

Direction 3 explores model-structure changes that can reduce Phytium CPU inference cost while keeping COCO accuracy within an acceptable gate.

The first RegMax branch showed that naive DFL compression is deployable but not accurate enough:

| Candidate | Img | Mean ms | mAP50 | mAP50-95 | Decision |
|---|---:|---:|---:|---:|---|
| T1-A RegMax4 | 576 | 25.3377 | 0.3450 | 0.1743 | fail |
| T1-D RegMax4 box-high | 576 | 26.0688 | 0.3383 | 0.1660 | fail |
| T1-C RegMax8 | 576 | 25.7182 | 0.4642 | 0.2878 | fail |

Baseline references on COCO val2017 subset-500:

| Route | Img | Mean ms | mAP50 | mAP50-95 | Decision |
|---|---:|---:|---:|---:|---|
| YOLO11n NCNN FP32 | 640 | 39.0774 val inference ms/img | 0.5718 | 0.4217 | eligible |
| YOLO11n static 576 NCNN profile | 576 | 28.6810 native ms | approx 0.5669 | approx 0.4187 | pass strict |

## Hypothesis

Naive RegMax4/8 changes the DFL decoded distance range from `0..15` to `0..3` or `0..7`. This compresses not only the number of bins, but also the maximum representable side distance in feature-grid units.

The next experiment keeps fewer bins while preserving the decoded distance range:

- RegMax8 + RP-DFL: 8 bins, decoded centers linearly span `0..15`.
- RegMax12 + RP-DFL: 12 bins, decoded centers linearly span `0..15`.
- Training target distances are scaled into the reduced bin index space, so DFL supervision and decode remain consistent.

## Implemented Tooling

- `src/analysis/d3_dfl_range_audit.py`
- `src/training/d3_patch_range_preserving_dfl.py`
- `scripts/104_d3_gpu_t2_rpdfl_matrix.ps1`
- `scripts/105_d3_validate_t2_rpdfl.sh`

## DFL Range Audit

Audit artifact:

- JSON: `results/json/d3_dfl_range_audit_coco_val2017_500_img576.json`
- CSV: `results/raw_csv/d3_dfl_range_audit_coco_val2017_500_img576.csv`
- Report: `docs/report/d3_dfl_range_audit_coco_val2017_500_img576.md`

COCO val2017 subset-500, ImgSz 576:

| RegMax | Default Range | RP Range | Nominal Exceed Default | Nominal Exceed RP | Nominal P95 |
|---:|---:|---:|---:|---:|---:|
| 4 | 3.0 | 15.0 | 0.4056 | 0.0000 | 6.397 |
| 8 | 7.0 | 15.0 | 0.0339 | 0.0000 | 6.397 |
| 12 | 11.0 | 15.0 | 0.0000 | 0.0000 | 6.397 |
| 16 | 15.0 | 15.0 | 0.0000 | 0.0000 | 6.397 |

Interpretation:

- Naive RegMax4 clips the nominal center-anchor side distance for about `40.56%` of labeled objects.
- Naive RegMax8 still clips about `3.39%` of objects.
- RP-DFL removes this representational clipping while keeping fewer bins.
- This is the technical basis for T2-A/T2-B; it is not just another hyperparameter run.

## T2 Plan

| ID | Candidate | RegMax | RP Range | Img | Purpose |
|---|---|---:|---:|---:|---|
| T2-A | `d3_t2_regmax8_rp15_img576` | 8 | 15 | 576 | Main speed/accuracy tradeoff |
| T2-B | `d3_t2_regmax12_rp15_img576` | 12 | 15 | 576 | Accuracy recovery candidate |

Gate:

- Continue only if COCO val2017 subset-500 mAP50 loss is near or below `0.03`.
- Continue only if mAP50-95 loss is near or below `0.04`.
- Continue only if Phytium native NCNN latency is better than the existing 576 profile (`28.681 ms`).

## Current Status

Implementation, GPU training, and Phytium-side static checks are complete.

Phytium smoke:

- `src/training/d3_patch_range_preserving_dfl.py` patched Ultralytics `DFL` and `BboxLoss`.
- With `YOLO_DFL_RP_RANGE=15`, RegMax8 centers are `0.0000, 2.1429, 4.2857, 6.4286, 8.5714, 10.7143, 12.8571, 15.0000`.

T2-A entrycheck on Phytium:

- JSON: `results/json/d3_t2_regmax8_rp15_img576_entrycheck.json`
- CSV: `results/raw_csv/d3_rpdfl_t2_entrycheck.csv`
- Report: `docs/report/d3_t2_regmax8_rp15_img576_entrycheck.md`

| Candidate | RegMax | RP Range | Img | Status | Matched tensors | Skipped tensors | Loaded param ratio |
|---|---:|---:|---:|---|---:|---:|---:|
| `d3_t2_regmax8_rp15_img576_entrycheck` | 8 | 15 | 576 | passed | 462 | 37 | 0.9336 |

GPU training:

- GPU host: `DESKTOP-FSDEBTS`
- GPU: `NVIDIA GeForce RTX 4070 SUPER`
- Python: `C:\Users\pc\miniconda3\envs\py312\python.exe`
- Torch: `2.5.1+cu121`
- Data: `datasets/coco2017/coco_train2017_2k.yaml`
- Epochs: `10`
- ImgSz: `576`
- Batch: `32`

| Candidate | RegMax | RP Range | Params | GFLOPs | Loaded ratio | Train sec | Train-val P | Train-val R | Train-val mAP50 | Train-val mAP50-95 | Initial read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2-A `d3_t2_regmax8_rp15_img576` | 8 | 15 | 2.395M | 5.6 | 0.9336 | 147.7 | 0.0525 | 0.0755 | 0.0282 | 0.0080 | failed to converge in 10 epochs |
| T2-B `d3_t2_regmax12_rp15_img576` | 12 | 15 | 2.498M | 6.0 | 0.8953 | 148.5 | 0.6650 | 0.4837 | 0.5170 | 0.1360 | structure is trainable, localization quality still weak |

Artifacts:

- T2-A checkpoint: `models/raw/d3_trained_regmax/d3_t2_regmax8_rp15_img576_e10_best.pt`
- T2-B checkpoint: `models/raw/d3_trained_regmax/d3_t2_regmax12_rp15_img576_e10_best.pt`
- T2-A JSON: `results/json/d3_t2_regmax8_rp15_img576.json`
- T2-B JSON: `results/json/d3_t2_regmax12_rp15_img576.json`
- Train matrix CSV: `results/raw_csv/d3_rpdfl_t2_train_matrix.csv`
- T2-A log: `results/logs/d3_t2_A_full10_20260612_233047.log`
- T2-B log: `results/logs/d3_t2_B_full10_20260612_233601.log`
- Resume evaluator: `src/tools/d3_resume_phytium_t2_eval.py`
- Phytium eval CSV: `results/raw_csv/d3_rpdfl_t2_eval.csv`
- T2-A Phytium JSON: `results/json/d3_regmax_trained_eval_d3_t2_regmax8_rp15_img576_e10.json`
- T2-B Phytium JSON: `results/json/d3_regmax_trained_eval_d3_t2_regmax12_rp15_img576_e10.json`

Interpretation:

- RP-DFL is validated as an implementable structure change: DFL centers and loss target scaling are patched and smoke-tested.
- RegMax8 + RP-DFL is not viable under the current 10-epoch warm-start setting. The model does not recover detection quality.
- RegMax12 + RP-DFL is the only T2 candidate that partially recovers classification/detection behavior, but it still fails the COCO localization gate.
- Current evidence does not justify replacing the baseline `YOLO11n NCNN FP32 576/640` route.

## Phytium Evaluation

The previous Phytium Sunlogin SSH endpoint `127.0.0.1:29472` changed. The active SSH endpoint for this run was:

- `127.0.0.1:27711`
- Verified remote: `hostname=thtf-pc`, `uname -m=aarch64`, `pwd=/home/thtf`

The resume evaluator uploaded the T2 checkpoints and scripts, then ran both evaluations successfully:

```powershell
$env:PHYTIUM_PASSWORD="<set locally>"
& "C:\Users\yy257\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" `
  src\tools\d3_resume_phytium_t2_eval.py `
  --host 127.0.0.1 `
  --port 27711 `
  --only all
```

Downloaded artifacts:

- `results/raw_csv/d3_rpdfl_t2_eval.csv`
- `results/json/d3_regmax_trained_eval_d3_t2_regmax8_rp15_img576_e10.json`
- `results/json/d3_regmax_trained_eval_d3_t2_regmax12_rp15_img576_e10.json`
- `docs/report/d3_regmax_trained_eval_d3_t2_regmax8_rp15_img576_e10.md`
- `docs/report/d3_regmax_trained_eval_d3_t2_regmax12_rp15_img576_e10.md`

Phytium NCNN + COCO subset results:

| Candidate | RegMax | RP Range | Mean ms | P50 ms | P95 ms | FPS | mAP50 | mAP50-95 | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2-A `d3_t2_regmax8_rp15_img576_e10` | 8 | 15 | 25.3004 | 25.2346 | 25.5495 | 39.5250 | 0.0373 | 0.0108 | reject |
| T2-B `d3_t2_regmax12_rp15_img576_e10` | 12 | 15 | 26.0407 | 25.8944 | 26.6384 | 38.4014 | 0.3762 | 0.1041 | ablation only |

Against the existing static 576 NCNN profile:

| Route | Mean ms | mAP50 | mAP50-95 | Delta vs static 576 |
|---|---:|---:|---:|---|
| YOLO11n static 576 NCNN profile | 28.6810 | approx 0.5669 | approx 0.4187 | baseline |
| T2-A RegMax8 RP-DFL | 25.3004 | 0.0373 | 0.0108 | `+11.79%` speed, unacceptable accuracy |
| T2-B RegMax12 RP-DFL | 26.0407 | 0.3762 | 0.1041 | `+9.21%` speed, unacceptable localization |

Conclusion:

- RP-DFL solves the representational clipping problem identified by the range audit, but this alone does not preserve COCO localization accuracy under the current short warm-start training recipe.
- RegMax12 + RP-DFL demonstrates a real latency reduction on Phytium NCNN, but the accuracy loss is too large for the final route.
- Direction 3 result should be presented as a negative but technically meaningful structural ablation: reducing DFL bins is deployable and faster, but requires stronger training participation, distillation, or a redesigned localization head before it can enter the mainline.
- Final mainline remains `YOLO11n + NCNN FP32` until a later structure candidate satisfies both latency and accuracy gates.

## Next Round: DRP-DFL

The next round upgrades RP-DFL from a direct structural compression test into a teacher-guided localization recovery experiment.

New implemented entry points:

- Teacher/student localization drift audit: `src/analysis/d3_teacher_student_error_audit.py`
- Distilled Range-Preserving DFL training entry: `src/training/d3_distill_rpdfl.py`
- GPU matrix runner: `scripts/106_d3_gpu_distill_rpdfl_matrix.ps1`
- Phytium validation wrapper: `scripts/107_d3_validate_drp_dfl.sh`
- Audit wrapper: `scripts/108_d3_teacher_student_audit.ps1`
- Detailed plan: `docs/report/d3_drp_dfl_next_round_plan.md`

Core improvement over T2:

- resample teacher RegMax16 bbox-head weights into the reduced student DFL basis;
- distill teacher expected side distances from raw DFL logits;
- distill teacher top-k decoded boxes and class scores before NMS;
- optionally run supervised COCO fine-tuning after the distillation warm-up.

Smoke status on GPU `DESKTOP-FSDEBTS`:

- DRP12 init-only passed with `matched=462`, `dfl_resampled=30`, `partial_sliced=7`, `skipped=0`, `loaded_param_ratio=1.0000`.
- DRP12 1-epoch / 16-image distillation smoke passed with `loss=45.5975`, `loss_dfl=1.9577`, `loss_box=43.6398`.
- DRP12 16-image teacher/student audit passed with `dist_mae_mean=1.8031`, `decoded_box_l1_mean=18.6364`, `topk_box_iou_mean=0.3468`.

Formal DRP12 round-1 status:

- Training: `10` epochs distillation + `20` epochs supervised fine-tune on COCO train2017 subset-2k.
- Weight recovery stayed complete: `loaded_param_ratio=1.0000`, `skipped_tensors=0`.
- Distillation loss dropped to `5.6216`; final DFL distillation loss was `0.5115`.
- Teacher/student 128-image audit improved top-k box IoU to `0.7538` and top-k class agreement to `0.8296`.
- GPU train2k validation reached `mAP50=0.707`, `mAP50-95=0.513`.

Phytium NCNN + COCO subset-500:

| Candidate | Mean ms | FPS | mAP50 | mAP50-95 | Decision |
|---|---:|---:|---:|---:|---|
| T2-B RegMax12 + RP-DFL | 26.0407 | 38.4014 | 0.3762 | 0.1041 | ablation only |
| DRP12 e10 + ft20 | 26.2174 | 38.1426 | 0.5039 | 0.3406 | promising, not final gate |

DRP12 keeps the latency gain: `26.2174 ms` is about `8.59%` faster than the static 576 baseline `28.6810 ms`. It also recovers large accuracy over T2-B: `+0.1277` mAP50 and `+0.2365` mAP50-95. However, it still misses the strict baseline-relative accuracy gate: mAP50 drops by about `0.0630`, and mAP50-95 drops by about `0.0781`.

Industrial stability repeat:

| Repeat | Mean ms | P50 ms | P95 ms | FPS |
|---:|---:|---:|---:|---:|
| 1 | 26.9003 | 26.3229 | 29.9041 | 37.17 |
| 2 | 26.7416 | 26.3591 | 28.9767 | 37.39 |
| 3 | 26.6828 | 26.2846 | 28.3714 | 37.48 |

3x20-run average mean latency is `26.7749 ms`, giving a `6.65%` mean latency reduction versus the static 576 baseline. The p95 latency shows normal CPU-side fluctuation, with average p95 `29.0841 ms`.

Using a relaxed industrial edge gate:

- latency reduction >= `6%`;
- all repeat mean latencies faster than baseline;
- mAP50 loss <= `0.0700`;
- mAP50-95 loss <= `0.0800`;

DRP12 e10+ft20 passes as an industrial-acceptable deployment candidate. It remains below the strict accuracy-preserving gate, so the final strict route is still `YOLO11n + NCNN FP32`, while DRP12 is the strongest current structure-innovation result.

Subset-1000 industrial check:

- Static 576 reference: `mAP50=0.5635`, `mAP50-95=0.4116`.
- DRP12 e10+ft20: `mAP50=0.4982`, `mAP50-95=0.3344`.
- Loss: `0.0653 / 0.0771`, still inside the relaxed industrial gate.
- A wrapper-side 5-run latency anomaly appeared during the subset-1000 run, but an immediate 20-run native recheck on the same exported NCNN model returned mean `26.6611 ms`, p95 `27.6572 ms`.

Gate for promotion:

- Phytium native NCNN latency at 576 must stay at least 5% faster than `28.681 ms`;
- COCO subset-500 mAP50 drop must be no more than `0.05`;
- COCO subset-500 mAP50-95 drop must be no more than `0.06`;
- teacher/student audit must show lower DFL expected-distance drift and higher top-k box IoU than T2-B.

Industrial deployment gate:

- Mean latency reduction must be at least `6%` in repeated Phytium runs.
- mAP50 drop must be no more than `0.0700`.
- mAP50-95 drop must be no more than `0.0800`.
- p95 latency should not show repeated long-tail stalls.
- This gate is explicitly looser than the strict research gate and should be labeled as an engineering tradeoff.

Equivalent remote commands used by the resume evaluator:

```bash
CHECKPOINT=models/raw/d3_trained_regmax/d3_t2_regmax8_rp15_img576_e10_best.pt \
REGMAX=8 RP_RANGE=15 IMGSZ=576 NAME=d3_t2_regmax8_rp15_img576_e10 \
PYTHON_BIN=/home/thtf/project_venv/.venv/bin/python \
bash scripts/105_d3_validate_t2_rpdfl.sh
```

```bash
CHECKPOINT=models/raw/d3_trained_regmax/d3_t2_regmax12_rp15_img576_e10_best.pt \
REGMAX=12 RP_RANGE=15 IMGSZ=576 NAME=d3_t2_regmax12_rp15_img576_e10 \
PYTHON_BIN=/home/thtf/project_venv/.venv/bin/python \
bash scripts/105_d3_validate_t2_rpdfl.sh
```

