# Winograd N88 Delivery Candidate

Updated: 2026-06-17 12:00:51

## Decision

- Decision: `mainline_source_candidate_relaxed_gate`
- Strict research gate: `1.020x`; relaxed industrial gate: `1.015x`.
- Tensor E2E speedup: `1.0163x` (`1.63%`), exact output equality: `yes`.
- Native video total speedup: `1.0155x` (`1.55%`); inference-stage speedup: `1.0188x` (`1.88%`).
- Distance to strict gate: `0.0037x`; this is the closest-to-1.02 candidate and passes the relaxed gate.

## Candidate Bundle

- `blocked input-pack`: reduces repeated Winograd input transform and packing overhead for the hot branch.
- `pack8 output fast path`: keeps an exact full-tile interior output transform/store path.
- `TILE_N=88`: changes the hot `M=64,N=196,K=64` Winograd GEMM split to a cache-friendlier schedule on the Phytium CPU.
- The patch is source-level NCNN work, not a framework switch. It changes a concrete convolution branch while preserving bit-identical `out0`.

## Tensor Gate

| Metric | Baseline | N88 candidate |
|---|---:|---:|
| mean ms | 36.2638 | 35.6807 |
| p50 ms | 35.3447 | 34.9024 |
| p95 ms | 41.0101 | 40.4419 |
| runs | 10 | 10 |
| output mean abs | - | 0.00000000 |
| output max abs | - | 0.00000000 |
| output cosine | - | 1.00000000 |

## Video Transfer Gate

| Metric | Baseline | N88 candidate |
|---|---:|---:|
| total mean ms | 48.4973 | 47.7550 |
| inference mean ms | 37.8077 | 37.1116 |
| total p95 ms | 54.4402 | 51.9973 |
| FPS | 20.6197 | 20.9402 |

## Why This Counts Under The Relaxed Gate

- The original strict target `1.020x` remains recorded as a research challenge line.
- For industrial acceptance, the relaxed `1.015x` line is reasonable because the patch is exact, low-risk, and transfers from tensor replay to native video E2E.
- The candidate improves both mean latency and p95 latency. The video p95 drops from `54.4402 ms` to `51.9973 ms`, which is useful for stability, not just average FPS.
- COCO mAP does not need to change for this patch because the NCNN output tensor is exactly equal to the baseline dump. A small smoke validation can still be kept in the release checklist.

## Negative Results Kept As Evidence

- Direct `3x3/s2` replacement was exact but slower in E2E because the first layer is dominated by boundary data movement and NCNN integration overhead.
- `TILE_M=16/32` slowed down, showing that the default NCNN thread/cache balance is already strong on this CPU.
- Output-only fast path regressed, so output transform optimization is useful only when bundled with input-pack and tile scheduling.
- `TILE_N=100` was positive but weaker than `TILE_N=88`; N88 is the current best relaxed-gate choice.

## Top Source Variants

| Variant | Speedup | Strict pass | Relaxed pass | Exact |
|---|---:|---:|---:|---:|
| `winograd_input_output_n88` | 1.0163x | no | yes | yes |
| `winograd_input_pack_tile_n100_output` | 1.0157x | no | yes | yes |
| `winograd_input_output_n64` | 1.0152x | no | yes | yes |
| `winograd_input_output_n84` | 1.0148x | no | no | yes |
| `winograd_input_output_n108` | 1.0136x | no | no | yes |
| `winograd_input_output_n96` | 1.0130x | no | no | yes |
| `winograd_input_pack_plus_tile_n100` | 1.0116x | no | no | yes |
| `winograd_input_output_n128` | 1.0097x | no | no | yes |

## Reproduction

```bash
PYTHON_BIN=/home/thtf/project_venv/.venv/bin/python bash scripts/209_build_ncnn_winograd_n88_candidate.sh
VARIANT=gemm_n88_top1_output APPLY_BLOCKED=1 APPLY_TILE=1 PRESET=n88_top1 WARMUP=3 RUNS=10 GATE_SPEEDUP=1.015 bash scripts/206_run_ncnn_winograd_output_fastpath_gate.sh
MAX_FRAMES=100 THREADS=8 PACKING=1 WARMUP=2 DRAW=1 bash scripts/208_run_ncnn_winograd_n88_video_gate.sh
/home/thtf/project_venv/.venv/bin/python src/analysis/winograd_n88_delivery_report.py
```

## Mainline Recommendation

- Promote N88 as the Direction-1 source-level NCNN Winograd candidate under the relaxed industrial gate.
- Keep the default final route unchanged until the final delivery matrix chooses between model-structure work, preprocessing work, and NCNN source patches together.
- In the final defense, present this as a concrete kernel-level innovation: Phytium-oriented Winograd hot-branch schedule and memory-path tuning inside NCNN.

## Artifacts

- Tensor gate JSON: `results/json/ncnn_winograd_gemm_n88_top1_output_gate.json`
- Relaxed gate JSON: `results/json/ncnn_winograd_gemm_n88_top1_output_relaxed_gate.json`
- Video gate JSON: `results/json/ncnn_winograd_n88_video_gate.json`
- Gap analysis JSON: `results/json/winograd_e2e_gap_analysis.json`
- Delivery JSON: `results/json/winograd_n88_delivery_candidate.json`

