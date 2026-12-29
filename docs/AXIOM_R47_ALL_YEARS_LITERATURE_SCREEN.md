# All-years arXiv screen for the R46 bottleneck

Earlier 2026 screening covered 24,715 unique abstracts from the three specified categories. This round submitted eight targeted arXiv API searches without any publication-date restriction across quantum physics, information/coding theory, mathematical numerical analysis, symbolic computation, algorithms and algebraic geometry. All eight result sets exhausted: 1,772 returned records, 1,643 unique IDs, 262,407 abstract words, 1993–2026. Exact queries/counts are in `benchmarks/r47/arxiv-all-years/coverage.json`; ranked complete returned index and per-track shortlist are in CSV. This is all-years targeted retrieval, not a claim to have individually read all millions of arXiv papers. The keyword score uses title weight3 and abstract weight1 and is not a validated recall or evidence-quality metric.

## Practical connections to the work

| Primary source | Application and scope |
|---|---|
| [Space-efficient binary-field multiplication](https://arxiv.org/abs/1910.02849) (2019) | In-place Karatsuba variants avoid extra ancillas; count CNOT and native gate cost at actual field sizes, not asymptotic alone. |
| [Binary extension FFT and RS codes](https://arxiv.org/abs/1503.05761) (2015) and [FFT/modular approach RS decoding](https://arxiv.org/abs/2207.11079) (2022) | Additive evaluation/subspace interpolation; actual root-stage native reduction independently tested. General classical decoder operation count is not quantum gate count. |
| [Optimizing half-GCD](https://arxiv.org/abs/2212.12389) (2022) | Compare exact degree-17 half-Bézout and full degree-35 routes; implement low-workspace quotient transcript, not merely count classical multiplications. |
| [DQI optimized circuits](https://arxiv.org/abs/2510.10967) (2025) | Existing relevant implicit Bézout coefficient access and in-place EEA architecture. Compare with our measured stage, not claim novelty of Bézout representation. |
| [Efficient interpolation-based RS decoding](https://arxiv.org/abs/2307.00891) (2023) | Alternative key-equation reconstruction; enforce degree bounds on forced input gaps, not just generic projective charts. |
| [Symmetric tensor bounds](https://arxiv.org/abs/1601.00126) (2016), [asymmetric Chudnovsky construction](https://arxiv.org/abs/1611.02883) (2016), [projective-line algorithms](https://arxiv.org/abs/2007.16082) (2020) | Prospect for lower bilinear multiplication ranks across F2 towers; bounds do not directly yield finite-size gate counts. |
| [Fewer multiplications for truncated binary products](https://arxiv.org/abs/2612.34217) (2026) | Exact certified truncated-product circuits; distinguish reduction modulo x^n from field multiplication modulo irreducible polynomial. |
| [ECFFT](https://arxiv.org/abs/2107.08473) (2021) | Field-agnostic fast polynomial transform; compare finite-size and reversible routing overhead. Existing small-degree tree result warns that asymptotics may not improve actual cost. |
| [Measurement-based uncomputation](https://arxiv.org/abs/2407.20167) (2024), [MBUndo](https://arxiv.org/abs/2611.02345) (2026) | Related established techniques, inspire paired phase-debt settlement; our explicit branchwise measured gate results are scoped, not a new uncomputation principle claim. |
| [Algebraic geometry codes and DQI](https://arxiv.org/abs/2510.06603) (2025) | Alternative research problems/field alphabets; cannot replace official Reed-Solomon benchmark function. |

Additional curated historical references and measured additive results are in `AXIOM_R47_ADDITIVE_ROOT_AND_HISTORICAL_SCREEN.md`. These primary papers were checked by abstract and targeted detailed inspection. The project hypotheses must be tested with actual native resource counts and independent exact phase restoration, not by multiplying published improvements together.
