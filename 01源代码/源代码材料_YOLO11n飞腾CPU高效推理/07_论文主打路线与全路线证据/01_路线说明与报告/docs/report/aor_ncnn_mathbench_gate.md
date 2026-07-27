# AOR vs NCNN Fast-Math Microbench

## Configuration

| Key | Value |
|---|---:|
| n | 262144 |
| rows | 32768 |
| softmax80_rows | 8192 |
| warmup | 10 |
| runs | 80 |
| has_neon | True |
| has_official_aor | True |

## Results

| Family | Benchmark | Baseline | Mean ms | p95 ms | Speedup | Max abs error |
|---|---|---|---:|---:|---:|---:|
| exp_neg | `scalar_exp_neg` | `reference` | 1.163498 | 1.165478 | -x | 0.00000000 |
| exp_neg | `ncnn_exp_ps_neg` | `scalar_exp_neg` | 0.568445 | 0.569980 | 2.0468x | 0.00000000 |
| exp_neg | `inline_aor_exp_neg` | `ncnn_exp_ps_neg` | 0.347226 | 0.349119 | 1.6371x | 0.00000000 |
| exp_neg | `official_aor_expf_neg` | `ncnn_exp_ps_neg` | 0.319519 | 0.321359 | 1.7791x | 0.00000000 |
| exp_neg | `official_aor_expf_1u_neg` | `ncnn_exp_ps_neg` | 0.402603 | 0.404120 | 1.4119x | 0.00000000 |
| sigmoid | `scalar_sigmoid` | `reference` | 1.409108 | 1.411019 | -x | 0.00000000 |
| sigmoid | `ncnn_sigmoid_ps` | `scalar_sigmoid` | 0.704482 | 0.706000 | 2.0002x | 0.00000800 |
| sigmoid | `inline_aor_sigmoid` | `ncnn_sigmoid_ps` | 0.869571 | 0.871179 | 0.8101x | 0.00000000 |
| sigmoid | `official_aor_sigmoid` | `ncnn_sigmoid_ps` | 0.961615 | 0.963459 | 0.7326x | 0.00000000 |
| swish | `scalar_swish` | `reference` | 1.430646 | 1.432718 | -x | 0.00000000 |
| swish | `ncnn_swish_sigmoid_ps` | `scalar_swish` | 0.737636 | 0.739459 | 1.9395x | 0.00002700 |
| swish | `inline_aor_swish` | `ncnn_swish_sigmoid_ps` | 0.903860 | 0.905379 | 0.8161x | 0.00000100 |
| swish | `official_aor_swish` | `ncnn_swish_sigmoid_ps` | 0.962542 | 0.964039 | 0.7663x | 0.00000100 |
| softmax10 | `scalar_softmax10` | `reference` | 2.670561 | 2.673477 | -x | 0.00000000 |
| softmax10 | `ncnn_softmax10` | `scalar_softmax10` | 1.927950 | 1.932598 | 1.3852x | 0.00000000 |
| softmax10 | `inline_aor_softmax10` | `ncnn_softmax10` | 1.651680 | 1.656718 | 1.1673x | 0.00000000 |
| softmax10 | `official_aor_softmax10` | `ncnn_softmax10` | 1.612588 | 1.617098 | 1.1956x | 0.00000000 |
| softmax12 | `scalar_softmax12` | `reference` | 3.026404 | 3.033617 | -x | 0.00000000 |
| softmax12 | `ncnn_softmax12` | `scalar_softmax12` | 2.135035 | 2.137797 | 1.4175x | 0.00000000 |
| softmax12 | `inline_aor_softmax12` | `ncnn_softmax12` | 1.802912 | 1.805698 | 1.1842x | 0.00000000 |
| softmax12 | `official_aor_softmax12` | `ncnn_softmax12` | 1.756014 | 1.758258 | 1.2158x | 0.00000000 |
| softmax16 | `scalar_softmax16` | `reference` | 3.928536 | 3.948896 | -x | 0.00000000 |
| softmax16 | `ncnn_softmax16` | `scalar_softmax16` | 2.736684 | 2.740197 | 1.4355x | 0.00000000 |
| softmax16 | `inline_aor_softmax16` | `ncnn_softmax16` | 2.294626 | 2.298917 | 1.1926x | 0.00000000 |
| softmax16 | `official_aor_softmax16` | `ncnn_softmax16` | 2.232130 | 2.235997 | 1.2260x | 0.00000000 |
| softmax80 | `scalar_softmax80` | `reference` | 4.080149 | 4.085075 | -x | 0.00000000 |
| softmax80 | `ncnn_softmax80` | `scalar_softmax80` | 2.593566 | 2.595797 | 1.5732x | 0.00000000 |
| softmax80 | `inline_aor_softmax80` | `ncnn_softmax80` | 2.041282 | 2.044958 | 1.2706x | 0.00000000 |
| softmax80 | `official_aor_softmax80` | `ncnn_softmax80` | 1.962463 | 1.965798 | 1.3216x | 0.00000000 |
| dfl10 | `scalar_dfl10` | `reference` | 2.978779 | 2.982717 | -x | 0.00000000 |
| dfl10 | `ncnn_dfl10` | `scalar_dfl10` | 2.235112 | 2.238838 | 1.3327x | 0.00000100 |
| dfl10 | `inline_aor_dfl10` | `ncnn_dfl10` | 1.958535 | 1.961578 | 1.1412x | 0.00000200 |
| dfl10 | `official_aor_dfl10` | `ncnn_dfl10` | 1.919995 | 1.923398 | 1.1641x | 0.00000200 |
| dfl12 | `scalar_dfl12` | `reference` | 3.327769 | 3.330017 | -x | 0.00000000 |
| dfl12 | `ncnn_dfl12` | `scalar_dfl12` | 2.437012 | 2.438917 | 1.3655x | 0.00000200 |
| dfl12 | `inline_aor_dfl12` | `ncnn_dfl12` | 2.105082 | 2.106998 | 1.1577x | 0.00000200 |
| dfl12 | `official_aor_dfl12` | `ncnn_dfl12` | 2.058663 | 2.060698 | 1.1838x | 0.00000200 |
| dfl16 | `scalar_dfl16` | `reference` | 4.317866 | 4.322516 | -x | 0.00000000 |
| dfl16 | `ncnn_dfl16` | `scalar_dfl16` | 3.130087 | 3.133736 | 1.3795x | 0.00000300 |
| dfl16 | `inline_aor_dfl16` | `ncnn_dfl16` | 2.687520 | 2.690077 | 1.1647x | 0.00000300 |
| dfl16 | `official_aor_dfl16` | `ncnn_dfl16` | 2.626221 | 2.629777 | 1.1919x | 0.00000300 |

## Gate Decision

- Decision: `promote_tail_math_candidate`.
- official_aor_expf_neg vs ncnn_exp_ps_neg: 1.7791x.
- official_aor_swish vs ncnn_swish_sigmoid_ps: 0.7663x.
- official_aor_softmax12 vs ncnn_softmax12: 1.2158x.
- official_aor_dfl12 vs ncnn_dfl12: 1.1838x.
- Promotion to NCNN source patch requires official AOR to beat NCNN neon_mathfun on the same distribution, then pass tensor/video E2E and COCO gates.
- This report compares against NCNN vector math, not scalar libm; that is the relevant bar for a whole-inference fast-math upgrade.
