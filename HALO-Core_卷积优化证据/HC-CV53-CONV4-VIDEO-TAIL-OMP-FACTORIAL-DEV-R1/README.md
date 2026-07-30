# HC-CV53 conv4 video-tail OMP factorial diagnostic R1

- Decision: `REJECT_PASSIVE_WAIT_AS_TAIL_FIX`
- Scope: diagnostic only; cannot promote or replace HC44.
- Same frozen HC51-linked video binary for all four arms.

| Policy | Mean save median | Mean wins | P50 save median | P95 save median | P95 wins | Local conv4 mean save | Local conv4 P95 save |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 0.803900 ms | 3/3 | 0.611700 ms | 1.108900 ms | 2/3 | 0.663174 ms | 0.801778 ms |
| passive | 0.488700 ms | 3/3 | 0.490800 ms | 0.953800 ms | 3/3 | 0.602891 ms | 0.550744 ms |

## Diagnostic gates

| Gate | Result |
|---|:---:|
| same_binary_outputs_byte_identical | PASS |
| all_runs_have_600_phase_samples | PASS |
| passive_candidate_mean_saving_positive | PASS |
| passive_candidate_mean_wins_ge_2_of_3 | PASS |
| passive_candidate_p95_wins_ge_2_of_3 | PASS |
| passive_improves_incremental_p95_by_ge_0_10ms | FAIL |
