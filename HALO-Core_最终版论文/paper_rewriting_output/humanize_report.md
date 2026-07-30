# Humanize Check Report

- Matrix path: `humanize_matrix.md`
- Humanize tier: medium
- Matrix rows: 70
- Manuscript paragraphs: 89
- Coverage: 79%
- Sentence length stddev: 21.66
- Connector density: 0.04/1k chars
- Status: PASS

## Dimension Scores

### D1 sentence structure: WARNING [required]
- Metrics: sentence_count=923, length_stddev=21.78, sentence_length_cv=0.813, repeated_start_ratio=0.45, uniform_length_runs=92, short_sentence_ratio=0.46, long_sentence_ratio=0.03
- Affected units: S29-S31, S30-S32, S31-S33, S91-S93, S116-S118
- D1 sentence openings repeat too often: 45%.
- D1 consecutive sentences have near-identical lengths: ['S29-S31', 'S30-S32', 'S31-S33', 'S91-S93', 'S116-S118'].

### D2 paragraph similarity: WARNING [required]
- Metrics: paragraph_count=89, max_4gram_count=9, repeated_4gram_ratio=0.1444, paragraph_length_stddev=320.42, repeated_opening_ratio=0.0, min_paragraph_length=51, max_paragraph_length=2324, adjacent_paragraph_similarity_mean=0.147, adjacent_paragraph_similarity_max=0.407
- D2 repeated 4-gram ratio is elevated: 0.144 > 0.08 (max repeat count 9).

### D3 information density: PASS [required]
- Metrics: generic_phrase_density=0.0, information_anchor_density=39.11, generic_phrase_count=0, anchor_count=947, mechanism_term_count=68, ttr=0.4543, token_count=7462, unique_token_count=3390
- No dimension-specific risk found.

### D4 connector frequency: PASS [required]
- Metrics: connector_count=1, connector_density=0.04, max_paragraph_connector_density=4.93
- No dimension-specific risk found.

### D5 term-context matching: PASS [advisory]
- Metrics: frequent_terms_checked=12, contexts_checked=96, generic_context_ratio=0.0, mechanism_contexts=83, risky_terms=
- No dimension-specific risk found.

## Required Findings

- None

## Advisory Findings

- D1 sentence openings repeat too often: 45%.
- D1 consecutive sentences have near-identical lengths: ['S29-S31', 'S30-S32', 'S31-S33', 'S91-S93', 'S116-S118'].
- D2 repeated 4-gram ratio is elevated: 0.144 > 0.08 (max repeat count 9).

## Threshold Profile

- adjacent_similarity_max_fail: 0.65
- adjacent_similarity_mean_warning: 0.45
- max_4gram_count_warning: 5
- max_connector_density: 8
- max_generic_density: 7
- max_paragraph_connector_density: 14
- max_repeated_start_ratio: 0.35
- max_term_generic_context_ratio: 0.45
- min_info_anchor_density: 2.5
- min_paragraph_length_stddev: 25
- min_sentence_length_stddev: 6
- repeated_4gram_ratio_fail: 0.15
- repeated_4gram_ratio_warning: 0.08
- sentence_length_cv_fail: 0.25
- sentence_length_cv_warning: 0.35
- ttr_fail_en: 0.25
- ttr_fail_zh: 0.35
- ttr_warning_en: 0.32
- ttr_warning_zh: 0.42
