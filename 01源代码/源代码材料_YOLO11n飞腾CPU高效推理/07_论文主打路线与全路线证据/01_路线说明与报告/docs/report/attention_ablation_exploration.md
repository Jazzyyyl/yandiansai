# Attention/C2PSA Ablation Exploration

Updated: 2026-06-11 20:20:06

## Scope

- Experiment: no-training NCNN graph rewrites around the C2PSA attention-like block.
- Purpose: measure a speed lower bound before spending time on accuracy recovery or distillation.
- Speed gate: native tensor E2E speedup >= `1.030x`.
- Candidate-retention smoke gate: mean candidate count >= `0.50` of baseline.

## Baseline

- Baseline total: `36.513` ms/frame
- Baseline inference: `35.565` ms/frame
- Baseline candidates / kept: `9.21` / `1.93`

## Results

| Variant | Target | Total ms | Inference ms | FPS | Candidates | Kept | Speedup | Candidate Retention | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| local_only | `add_7` | 36.032 | 34.912 | 27.75 | 0.00 | 0.00 | 1.0134x | 0.0000 | fail |
| residual_only | `add_8` | 36.072 | 35.062 | 27.72 | 8.45 | 1.34 | 1.0122x | 0.9175 | fail |

## Variant Notes

- `local_only`: Remove MatMul/Softmax attention output and keep only the depthwise local mixer branch before conv_38. Removed path: `matmul_175,mul_6,softmax_1,matmultransb_0,reshape_167 contribution`.
- `residual_only`: Bypass the whole attention branch and pass the residual input directly to the next block. Removed path: `conv_37,attention,convdw_180,conv_38 contribution`.

## Decision

- Decision: `reject_attention_ablation_before_accuracy`.
- No attention ablation passes both speed and smoke gates, so COCO mAP is skipped for this round.

## Evidence

- Summary JSON: `results/json/attention_ablation_summary.json`
- Baseline JSON: `results/json/attention_ablation_baseline_native_e2e_100f.json`
- local_only rewrite JSON: `results/json/rewrite_ncnn_attention_local_only.json`
- local_only E2E JSON: `results/json/attention_local_only_native_e2e_100f.json`
- residual_only rewrite JSON: `results/json/rewrite_ncnn_attention_residual_only.json`
- residual_only E2E JSON: `results/json/attention_residual_only_native_e2e_100f.json`
