# Citation Quality Audit

- Output directory: `.`
- Scene: competition
- Target citation count: 20
- Entries analyzed: 30
- Verified: 30 | Mismatched: 0 | Dead: 0
- Overall quality score: 78/100
- Status: PASS

> Each entry below includes a teaching note explaining *why* the citation quality matters.

## Per-Citation Analysis

| ID | DOI | Type | Resolves | Title Match | Year Match | Score | Status |
|---|---|---|---|---|---|---|---|
| C001 | 10.52202/079017-3429 | sota | yes | 100% | yes | 95 | verified |
| C002 | https://proceedings.neurips.cc | sota | yes | 0% | no | 85 | verified |
| C003 | arXiv:2304.08069 | sota | yes | 0% | no | 75 | verified |
| C004 | arXiv:2308.05480 | sota | yes | 0% | no | 75 | verified |
| C005 | arXiv:2309.11331 | sota | yes | 0% | no | 75 | verified |
| C006 | https://openaccess.thecvf.com/ | benchmark | yes | 0% | no | 75 | verified |
| C007 | https://www.ecva.net/papers/ec | sota | yes | 0% | no | 85 | verified |
| C008 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 85 | verified |
| C009 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 85 | verified |
| C010 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C011 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C012 | https://openaccess.thecvf.com/ | application | yes | 0% | no | 75 | verified |
| C013 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C014 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C015 | https://openaccess.thecvf.com/ | application | yes | 0% | no | 75 | verified |
| C016 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C017 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C018 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C019 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 85 | verified |
| C020 | https://openaccess.thecvf.com/ | critique | yes | 0% | no | 75 | verified |
| C021 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C022 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C023 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C024 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C025 | https://openaccess.thecvf.com/ | sota | yes | 0% | no | 75 | verified |
| C026 | arXiv:2402.05628 | sota | yes | 0% | no | 85 | verified |
| C027 | arXiv:2407.06794 | sota | yes | 0% | no | 85 | verified |
| C028 | arXiv:2408.03291 | sota | yes | 0% | no | 85 | verified |
| C029 | 10.1145/3575693.3576933 | sota | yes | 100% | yes | 85 | verified |
| C030 | https://www.usenix.org/confere | sota | yes | 0% | no | 75 | verified |

## Citation Diversity Gaps

**Missing foundational method or theory papers.** Only 0 of 30 entries (0%). Cite the base methods your solution extends. Consider adding 1-3 foundational method or theory paper references.

**Missing dataset, benchmark, or evaluation protocol papers.** Only 1 of 30 entries (3%). Cite the competition dataset and evaluation protocol. Consider adding 1-3 dataset, benchmark, or evaluation protocol paper references.

**Missing survey, review, or meta-analysiss.** Only 0 of 30 entries (0%). Optional. Consider adding 1-3 survey, review, or meta-analysis references.


## Scene-Specific Citation Strategy

For **competition** papers, your citation strategy should:

- **direct task or state-of-the-art paper**: Cite the top-3 solutions from prior competitions or leaderboards.
- **foundational method or theory paper**: Cite the base methods your solution extends.
- **dataset, benchmark, or evaluation protocol paper**: Cite the competition dataset and evaluation protocol.
- **survey, review, or meta-analysis**: Optional.
- **domain-application or impact paper**: Cite real-world applications if your solution targets practical deployment.
- **limitation, robustness, reproducibility, or ethics paper**: Cite known limitations of competing approaches.

## Citation Strategy Principles

- **Diversity over density.** A narrow citation pool makes your Introduction read as insular. Mix SOTA, foundational, benchmark, survey, and application papers.
- **Recency signals engagement.** Most citations should be from the last 3 years. Older citations are fine for foundational work, but they need a reason to be there.
- **Verifiability is non-negotiable.** Every DOI must resolve. A dead DOI in your final paper is a credibility failure that reviewers notice immediately.
- **Type matters by venue.** Journals expect deep SOTA coverage. Reports expect broad survey coverage. Competitions expect benchmark and leaderboard coverage. Match your strategy to your scene.
