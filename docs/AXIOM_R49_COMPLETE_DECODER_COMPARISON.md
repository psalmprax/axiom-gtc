# R49 — coherent normalization and exceptional-domain correctness

**R39+ remains the complete competitive comparator.** This round addresses the two outstanding R48 correctness limitations: actual coherent evaluator conversion and actual complete dynamic handling of legal degrees/pivots. It does not claim that the new candidate is competitive. R39+ has 900 qubits and 317,207 static Toffoli-like gates. At 889 qubits, the same-error Q²T threshold is 325,105.457 static gates, assuming equal active/static ratio and repetition factor. Verification of the generic circuit on selected full-weight cases is not official acceptance; exception handling and cost must be considered separately.

## Actual complete research results

| Route | Addressed Q | CCX | Evidence |
|---|---:|---:|---|
| R49 direct rational/root phase, first generic full oracle |889|688,944|64 fresh full-weight raw-mask signed cases; no host-supplied evaluator; 0 phase/restoration errors|
| R49 integrated coherent normalizer, direct series |889|407,188|64 matched full-weight raw-mask signed cases, 70-anchor character split|
| R49 paired inverse-credit integrated normalizer |889|**403,624**|64 matched full-weight raw-mask signed cases; 0 phase/restoration errors|
| R49 complete all-weight dynamic fallback, independent |887|13,355,367|128 actual expanded C++ signed replays, including all 90 historical adversarial fixtures, all weights 0–35; 0 phase/restoration errors|

The 403,624-gate generic complete-phase circuit is a **41.41%** reduction versus the independently tested direct fallback. It exceeds the equal-error Q²T budget by about 78,519 static gates and has a projected Q²T ratio 1.241517 versus R39+ before accounting for its generic-only validity. Complete dynamic fallback covers exceptional pivots and lower weights on the disclosed panel, but costs about 42.10 times R39+ in static CCX. Neither is promoted or submitted.

## 1. Actual coherent evaluator, not a surrogate marker

D=a²+x b² and N=n0²+x n1². Two shared modular solves a*t_i=n_i mod b construct R=N/D' mod D in the original numerator register; the locator is preserved. The top-level layout maps D and N onto the existing synthesis bank and needs two scratch words, 876 allocated standalone, 888 retaining the high extraction carry. Forward and inverse require the same degree promise and exact phase restoration. The optimized inverse phase debt is repaid under a diagonal middle operation with the same Emitter and classical namespace.

The new normalization's key improvement is a telescoping reciprocal-series representation. For nested Euclidean pairs B_n,A_n=B_(n−1), let Q_n=A_n^(-1) N_n mod B_n and define V_n=reverse(Q_n)/reverse(B_n) modulo t^n. The ordinary quotient synthesis map Q_n=S+floor(B_n Q_(n−1)/A_n) gives:

    V_n[0:n−1] = V_(n−1)
    V_n[n−1] = (sum_j A_rev[j] V_(n−1)[n−1−j])/A_lead + S/B_lead

with char-two addition. The high word S is already retained in the RHS register; B_lead=q1*A_lead. Only one new dot product and two scalar scales are required per ascent level instead of repeated full triangular ratio transformations. Direct coupling fuses the top quotient conversion and a/b ratio transforms. Deferred reciprocal cleanup further reduces nonlinear gates, while exact measurement debts are restored.

| Normalizer | Paired CCX |
|---|---:|
| Direct native matched baseline |456,228|
| Interpolated shared RHS |321,156|
| Telescoping series |153,612|
| Direct series coupling |136,704|
| Final paired reciprocal-credit |**133,140**|

A 70.82% nonlinear reduction in the normalizer versus its matched direct baseline, with independent native 64 extraction/synthesis-derived cases, all 2,240 actual root magnitudes checked, zero phase/restoration errors. See AXIOM_R49_COHERENT_NORMALIZER.md and benchmarks/r49/normalizer-series-native.json. This algorithm still exceeds the competitive residual gate allowance; a radically cheaper modular arithmetic/decoder representation is necessary.

## 2. First complete generic alternative: derivative directly at the root

Instead of explicitly normalizing the evaluator, take an additive-FFT leaf carrying N(x), D(x), and evaluate D'(x) through the untouched high polynomial blocks. In the subspace basis, for index j with high bit 2^k the derivative covector coefficient in leaf coordinates is t_k' * X_(j−2^k)(x); D'(x) is obtained in another existing locator word and restored by inverse linear frame.

Over GF4096=GF64[w], w²=w+delta, compute the six-bit Norm(D'), invert it with the R48 value-only phase ledger, and project the numerator times conjugate derivative against each runtime mask into a six-bit trace-dual word. Two rank-15 projections plus six trace-contraction ANDs replace a full twelve-bit inverse and full field product. The normalized root phase kernel uses 113 CCX including 11 root-membership CCX, 25 reusable scratch bits. Local zero-denominator/mask controls and full coherent 64-case phase replay validate exact stated scope. It is slower in nonlinear cost than the final coherent normalizer, but an independent exact no-evaluator-supply reference.

## 3. Exact runtime masks and syndrome-character split

Root evaluator R=N/D' mod D carries amplitudes multiplied by x U(x). Compile the fixed nonzero scale 1/(x U(x)) directly into classically controlled parity rows; the user-supplied raw masks are not replaced with host-preprocessed inputs.

Every mask M_j is its trace-dual field coefficient. At 70 predetermined nonzero field anchors, interpolate a degree<70 polynomial u(x) satisfying M_j=dual(x_j u(x_j)). Its error phase is exactly Tr(sum_i u_i S_i), applied to the original syndrome. The residual mask vanishes at those 70 locations for every input mask. Evaluate u in a separate *classical* additive FFT bank, and apply the residual root phase on the remaining 4,025 nonzero field sites. The classical coefficients are uncomputed from the immutable mask input. This removes exactly 770 CCX from the normalized root scan (45,045→44,275) and adds classical bit operations, no additional qubits or changed problem. This is a fixed exact linear syndrome-character decomposition, not an assumption that all masks have low degree.

## 4. Exceptional pivots

The dynamic R43/R44 Laurent-quotient/packed bank was integrated with a new runtime-mask dual root phase. Its 887-qubit circuit handles the zero-weight syndrome and both ordinary and deliberately forced interior zero charts, without host pivot selection. The optimized native C++ expansion executed every literal gate on 128 GF4096 lanes and independently checked all intermediate polynomial banks and degree metadata. It restored all inputs and scratch and matched expected signs; gate tampering produced actual phase errors, establishing the error-mask path is connected. Small GF8 coverage is exhaustive on all 1,079 legal syndromes. This is the strongest actual complete exceptional-domain research oracle in this round; its cost is prohibitive and it is not an efficient R48 replacement.

See AXIOM_R49_COMPLETE_887Q_RUNTIME_ORACLE.md and benchmarks/r49-runtime-oracle. Generated compact literal macro templates are delivered separately and are **not KMB**.

## 5. Next competitive problem

Even if the generic root circuit's active gate count equals static and every shot were correct, its projected Q²T is 1.241517 times R39+. The generic route explicitly admits only the declared nonzero projective and Euclidean pivots. A separate complete dynamic fallback solves the sampled exceptional cases, but cannot be grafted on for free. Do not mix the cheapest route's resource count with the dynamic route's coverage.

The next architecture must remove approximately 79k CCX from the complete generic route and integrate genuinely cheap dynamic handling. Further candidate directions: fraction-free shared two-RHS Euclid and transpose/batched convolution, more efficient syndrome-to-rational polynomial compilation, or coherent root factorization with shared/classical QROM and dirty-space restoration. These are hypotheses, not admitted results.

## 6. Actual original-library named KMB and unfiltered failure diagnostic

The optimized 889-wire generic circuit was emitted with exactly 4,165 official registers (S0–S69, E0–E4094) in the original Verifiable Quantum Circuit Compilation format and reloaded through the user's original Kickmix package. It uses 51,944,352 native instructions, 403,624 static/actual per-shot Toffoli-like gates, reaction depth 2,143, and 120,868 classical bits. The raw KMB is 468,830,729 bytes, SHA-256 5a25fa941a3f082007b1fac88b59d858ac08baf9a8bf88433d4940796e2d6b28.

The original verifier register checker, field table, bit layout and unmodified distribution sampler were used:
- Selected 64 full-weight nonzero-pivot inputs: 0 value / 0 phase errors, original raw masks preserved.
- Unselected 256 shots drawn from the original DQI distribution: **250 value errors, 0 additional phase errors among restored shots**. The resulting 97.66% observed failure rate is far outside acceptance. No score, official certification, submission, or ranking advantage is asserted.
- The complete dynamic fallback's distinct all-weight adversarial correctness result must not be assigned to this KMB.

Evidence is in benchmarks/r49/official-named-generic.json. Reproduce with scripts/benchmark_r49_kickmix_named.py and the authorized original verifier package. The focused cross-version suite passed 21 tests. The generic binary is an experimental artifact delivered separately, deliberately not a replacement submission.
