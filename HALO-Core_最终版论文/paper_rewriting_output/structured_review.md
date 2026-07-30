# Structured Review and Editor Synthesis

- Independent-review validation: **PASS**
- Independence score: **0.88**
- Pairwise similarity: methods–contribution 0.1060；methods–clarity 0.1156；contribution–clarity 0.1282
- Manuscript reviewed: `final_paper/paper.zh.md`
- Rendered artifact checked by editor: `final_paper/paper.pdf`

## Methods & Reproducibility Reviewer

### Scores

| Dimension | Score |
|---|---:|
| Method description completeness | 4/5 |
| Assumption justification | 3/5 |
| Experimental design | 3/5 |
| Limitations acknowledgment | 4/5 |

Recommendation: **Major Revision** if judged as a research paper requiring stronger statistical and hardware-control evidence.

### Main findings

1. Pair counts are small and continuous frames are not independent replicates; paired raw values and interval estimates would improve confidence. `evidence_status: PARTIAL` — current 6/6 direction consistency is supported, high-power uncertainty claims are not made.
2. Performance governor and affinity do not replace per-run temperature/frequency traces. `evidence_status: PARTIAL` — paired interleaving mitigates noise, but thermal/frequency closure is missing.
3. The 0.391742 original PyTorch graph and the 0.379838604 FP32 budget parent need identity separation. `evidence_status: SUPPORTED` after revision — section 2.4 now identifies the latter as the HC-CV12 QAT-route materialized FP32 NCNN parent and gives hash prefixes.
4. Each K switch changes a composite implementation package, not one isolated submechanism. `evidence_status: SUPPORTED` after revision — section 4.3 now explicitly limits attribution to the composite path.
5. R2→R3 is a post-hoc accuracy-gate semantic repair and must not be called preregistered. `evidence_status: SUPPORTED` — sections 4.6 and 4.7 now distinguish it from the versioned speed gate.

## Contribution & Novelty Reviewer

### Scores

| Dimension | Score |
|---|---:|
| Contribution clarity | 4/5 |
| Novelty | 3/5 |
| Evidence-to-claim strength | 4/5 |
| Venue appropriateness | 4/5 |

Recommendation: **Minor Revision**.

### Main findings

1. F/P/G/K/U accounting is the strongest contribution-framing device; it prevents NCNN and mixed-precision gains from being relabeled as K-layer gains. `evidence_status: SUPPORTED`.
2. Novelty is a D3000/fixed-graph implementation and validation contribution, not invention of shape specialization, direct convolution or materialization avoidance. `evidence_status: SUPPORTED` — sections 1.2 and 5.2 already state this boundary.
3. Frozen-tensor A/B supports all three K paths, while adjacent complete-video A/B exists only for Conv2. `evidence_status: SUPPORTED` after revision — Chinese and English abstracts now state this asymmetry explicitly.
4. Component-level sub-ablation and Conv1/Conv7 adjacent-video tests would strengthen causal specificity. `evidence_status: MISSING` for the additional tests; section 5.5 records the gap rather than implying completion.

## Structure & Clarity Reviewer

### Scores from the independent text-only review

| Dimension | Score |
|---|---:|
| Overall structure | 3/5 |
| Section transitions | 3/5 |
| Figure/table integration | 1/5 |
| Writing clarity | 2/5 |

Recommendation from reviewer: **Major Revision**.

### Editor verification of presentation findings

The review prompt was generated from a normalized plain-text extraction. In that extraction, LaTeX lists become the word `enumerate`, citations become `[REF]`, table rows become `&`/`\\`, and image flowables are omitted. Those observations do not describe the final PDF.

- Missing/formless tables: `evidence_status: FALSE_POSITIVE`. The final PDF contains formatted tables 4-1 through 4-7 plus platform, route, attribution and reproduction tables.
- Missing figures: `evidence_status: FALSE_POSITIVE`. The final PDF contains four figures: system architecture, four-route latency, K-layer ablation and thread scaling.
- `[REF]` placeholders: `evidence_status: FALSE_POSITIVE`. The final PDF uses numbered citations and a 26-item reference list; LaTeX/BibTeX guard reports zero errors and warnings.
- `enumerate` and `center` leakage: `evidence_status: FALSE_POSITIVE`. Neither literal appears as a formatting defect in the rendered PDF.

The reviewer’s substantive concern about near-identical metric values is valid. `evidence_status: SUPPORTED` — section 2.3 already defines four timing boundaries; the paper now further distinguishes identity and use, while retaining 26.660 ms as the unified four-route main value and 26.673231 ms only as the adjacent-version authoritative promotion value.

## Editor Synthesis

### Agreement

All reviewers agree on three points:

1. The “overall system effect versus independent K-layer contribution” distinction is the manuscript’s central strength.
2. The three K switches prove composite path effects; they do not separately identify every submechanism.
3. More paired runs, interval estimates, thermal/frequency traces and Conv1/Conv7 video A/B would strengthen research-grade causal confidence.

### Disagreement resolved

The clarity reviewer’s low visual score conflicts with direct artifact inspection because the reviewer received a lossy text export. The editor gives precedence to the rendered artifact for presentation claims: 19 A4 pages, complete tables, four figures, formatted references, and no observed orphaned small table after the final keep-together fix.

### Revisions applied from review

| Priority | Applied change | Location | Status |
|---|---|---|---|
| High | State that all three K paths have frozen-tensor evidence but only Conv2 has adjacent complete-video evidence. | Chinese/English abstracts | CLOSED |
| High | Distinguish original YOLO11n FP32 accuracy from the HC-CV12 materialized FP32 QAT-route parent. | 2.4 | CLOSED |
| High | Limit each K result to the whole composite path, not no-pad/Ho16/outlined/H10 subfactors. | 4.3 | CLOSED |
| High | Separate versioned speed gates from the post-hoc R2→R3 accuracy-gate repair. | 4.7, cross-reference 4.6 | CLOSED |
| Medium | Change application wording from “already suitable” to “shows potential applicability” and add dropped-frame validation. | 5.3 | CLOSED |
| Medium | Add small-sample, non-independent-frame and missing thermal/frequency-trace limitations. | 5.5 | CLOSED |
| Medium | Keep captions with small tables in PDF generation. | build script and final PDF | CLOSED |

### Deferred items requiring new experiments

| Item | Why deferred | Effect on current claims |
|---|---|---|
| More restarts and confidence intervals | Requires rerunning formal experiments | Limits inferential precision; current direction-consistency claim remains supported |
| Per-run temperature/frequency trace | Requires new instrumentation | Limits mechanism/noise closure for sub-ms effects |
| Subfactor ablations inside Conv1/7/2 | Requires new code variants | Paper now claims composite paths only |
| Conv1/Conv7 adjacent-video A/B | Requires new formal video runs | Paper explicitly limits video retention evidence to Conv2 |
| ACL/XNNPACK/TVM same-machine baselines | Requires new ports and protocol alignment | Paper does not claim superiority over these unmeasured backends |

### Final editorial verdict

**Accept for the present competition-paper scope after incorporated revisions, with the deferred experiments treated as the next evidence program rather than silently assumed results.**

The central claims have `evidence_status: SUPPORTED` within the stated D3000/YOLO11n/640×640/frozen-identity scope. General ARM superiority, per-submechanism causality, high-power statistical precision and superiority over ACL/XNNPACK/TVM remain `evidence_status: MISSING` and are explicitly excluded from the paper’s conclusions.

