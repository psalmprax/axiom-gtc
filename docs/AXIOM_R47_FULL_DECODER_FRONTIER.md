# R47 — measured R46 architectural advance against frozen R39+

The project owner selected R39+ as the complete research comparator. See the [frozen manifest](https://github.com/psalmprax/axiom-loop/blob/b63f5a859a491291e86ed79333fdeb01eeb82c86/runs/axiom_r39plus/R39PLUS_FROZEN_BENCHMARK.json). R39+ has 900 allocated qubits, 317,207 static Toffoli-like gates, 163,877,475 instructions and matched official-core score components (4,096 cases, zero observed errors), but inherits a documented low-weight correctness gap. No official competition submission or stage changes.

## Strong measurable progress

| Research module | Prior | Candidate | Width and evidence |
|---|---:|---:|---|
| Generic extraction forward + reverse |187,362 CCX|166,872 CCX|889 addressed, 64 fresh nontrivial diagonal marker cases, zero phase/restoration errors; paired value-only phase credits, also validated in actual original Kickmix KMB (late confirmation below).|
| Generic polynomial synthesis + inverse|not previously emitted|70,887 CCX|889 addressed, 64 cases and exact signed diagonal marker; quotient/remainder coordinates and deferred HMR debt; the pair is scaled by the carry, not already monic or normalized.|
| Characteristic-two half-Bézout chart + inverse|117,780 CCX matched old scalar schedule|46,074 CCX|888 addressed, 64 extraction-derived full-weight locators, 2,240 independently checked root values, exact signed native C++ replay. D bank is temporarily re-encoded in p,q/scaffold. This is not a full normalized evaluator.|
| Normalized root phase|23,118,095 actual native KMB instructions|3,067,081 instructions|851 addressed, 64 matched official Kickmix cases exact, 45,045 CCX/HMR unchanged, modeled via actual official reaction depth 11. Literal CX 21,318,570→2,733,106; SWAP 1,466,010→460.|
| Dynamic zero-chart extraction + inverse|generic-only 889Q version|190,617 CCX|924 addressed, 90 cases including all weights and forced internal zeros, exact signed restoration; native flag compression not implemented.|

Preregistered arithmetic/branch model and exact evidence are retained. The generic extraction improvement is 20,490 CCX (10.94%). The root scan improvement is 86.73% actual native instructions, 87.18% literal CX, with unchanged width/CCX/depth. This is a true measured module improvement, not a complete competition-decoder result.

## Cost ledger (not an integrated circuit)

- R46 partial extraction+root reference: 187,362+45,045=232,407 CCX.
- R47 generic extraction+root: 166,872+45,045=211,917 CCX.
- Add new generic paired synthesis: 282,804 CCX; 34,403 remaining to tie corrected complete R39+ if comparable.
- Add best paired half-Bézout chart: 328,878 CCX, already 11,671 over the full R39+ static count **before** missing normalized evaluator conversion, integrated padding and control costs. These stage layouts and promised domains are not yet composed. This is not a verified integrated peak, complete CCX count, an official KMB score, or a proof that the goal is impossible.

## Correctness obstacles exposed rather than hidden

1. Forced legal early zero-chart cases show the historical projective tail/swap synthesis can reconstruct incorrect error words. The new dynamic extraction passes all 90 tested inputs as a reversible chart, including deliberately forced early zeros, but six historical word-synthesis failures required independent constrained CRT Padé reconstruction; correct in exact host diagnostics only. A compact 841-bit radix information bound for 35 head/flag symbols is proved, not a native implementation. Dynamic 924 width must be reduced to target.
2. The generic paired extraction forward stage is phase-debt carrying. Only the exact paired diagonal composition is verified; do not use it as standalone zero-phase transform. The same holds for paired synthesis and reciprocal credit. Whole middle stage must be independently shown diagonal before composing these ledgers.
3. Half-Bézout temporarily replaces the D bank by p,q and a scaffold. Monic scaling, restoring D, converting evaluator N/(x U D'), actual output-root interface, arbitrary runtime masks and cleanup still have to be solved together. Summing module counts is a planning comparison, not a result.
4. Runtime-mask trace-dual residue route saves cost for structured low-degree masks, not arbitrary 4095-word input. Arbitrary dense mask controls were refused. Balanced transfer trees require large retained banks at this problem size; no width or speed promotion.
5. Actual native bridge for prior R46 extraction confirms 1,035 fewer static T-like gates but 1.26% more native instructions and reverse reaction depth +7; the new paired extraction also has separately verified official Kickmix KMB module evidence. Whole-circuit scoring remains unavailable.

## Literature coverage

Prior 2026 categories: 24,715 unique abstracts from the official metadata harvest. Additional eight full result sets across all arXiv publication years (1993–2026): 1,643 unique abstracts, 262,407 words. Exact queries, counts, and ranked CSV in `benchmarks/r47/arxiv-all-years/`; historical ranked candidates and implementation experiments in the docs. This does not claim individual human-level review of the entire arXiv corpus.

Next research gate: discover joint synthesis/normalization representation that avoids repeated rational re-encoding while retaining arbitrary runtime mask semantics; lower dynamic extraction width, reproduce all forced zero-chart failures, and emit the entire circuit to the original official simulator. Retain the R39+ reference and its adversarial stress tests before any promotion.

Primary implementation documents: `AXIOM_R47_PAIRED_EXTRACTION_AND_GRAY_ROOT.md`, `AXIOM_R46_REVERSIBLE_SYNTHESIS.md`, `AXIOM_R46_HALF_BEZOUT.md`, `AXIOM_R46_ZERO_CHART_AND_PADE.md`, `AXIOM_R47_ADDITIVE_ROOT_AND_HISTORICAL_SCREEN.md`, `R46_OFFICIAL_KICKMIX_BRIDGE.md`, `AXIOM_R47_ALL_YEARS_LITERATURE_SCREEN.md`.

The optimized root-stage actual KMB is reproducible from the bridge and additive scan source. Also committed compressed binary parts and manifest in `benchmarks/r47/root-module-binary/`. The reconstructed full module is 27,563,977 raw bytes, SHA-256 `2a9b630f925539e18f06e1cdb228853902678473d77bba4c60c8d20affe4e851`. It is only a normalized-evaluator phase module with runtime masks, never a complete decoder.

**Late independent native confirmation:** the paired multiplication+division-credit extraction was exported through the original Kickmix bridge as an actual 889-wire KMB, 12,241,979 native instructions, 166,872 CCX, 11,820 HMR, 11,888 classical bits, official reaction depth 1,364. All 64 matched full-weight cases and independent nontrivial diagonal marker signs restored exactly, masks/helpers intact. Raw KMB SHA-256 `d3a1f3be359be0365eb0d660f0e0262b6ef92bb7f55e3b83dc648d9a5c9a36ce`. This upgrades the newest paired-extraction result from research IR to native module validation, **not** to complete decoder verification. The corresponding source, panel and receipt are retained. The integrated focused suite finished 34 passed, one skipped (optional Kickmix in the coordinator environment; independently exercised in the native bridge tests).
