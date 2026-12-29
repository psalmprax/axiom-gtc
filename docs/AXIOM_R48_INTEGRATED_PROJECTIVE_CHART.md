# R48 — recursive phase credits, shared projective chart and evaluator frontier

**Research candidate only. R39+ remains the frozen complete-decoder research comparator (900Q, 317,207 static Toffoli-like gates).** No competition submission/default-routing/stage change. R48 composes the previously isolated extraction, synthesis and half-Bézout charts in a single 889-wire actual KMB, but its diagonal marker is not a DQI error phase. The normalized root module is independently verified on syndrome-derived, host-normalized inputs. There is still no coherent link between these two modules.

## Actual measured and native results

| Stage | R47 | R48 | Evidence |
|---|---:|---:|---|
| Generic paired extraction |166,872 CCX|158,892 CCX|64 matched signed research-IR cases, 889Q|
| Generic paired synthesis |70,887 CCX|67,317 CCX|64 matched signed research-IR cases, 889Q|
| Paired half-Bézout |46,074 CCX|45,234 CCX|64 matched monic and 64 scaled/seeded native C++ signed replays, 888Q|
| Three chart stages together |not composed|271,443 CCX|actual original Kickmix KMB, 889Q, 43,367,155 native instructions, reaction depth 2,136, 64 fresh cases, one nongeneric degree-drop refusal|
| Variable-leading root phase |3,067,081 native instructions (monic)|3,025,367 native instructions (projective)|actual original Kickmix KMB, 45,045 CCX, 863Q, reaction depth 11, 64 full-weight syndrome-derived inputs normalized at word level|
| Root phase, weights 0–35 |monic promise only|64 cases exact|signed research-IR, including zero and padded/lower degree with arbitrary masks and nonzero locator|

All accepted actual gate tests had zero phase and restoration errors. The three chart stages were tested together with two nontrivial diagonal CZ markers and independent expected sign; no precomputed chart output was substituted. Both KMB files were exported through the original user-provided Kickmix library, reloaded and replayed independently. The native root results have a distinct input width and input contract from R47, not a universal speed claim.

R47 planning subtotal 328,878 → R48 **316,488**, down 12,390 (3.77%). This is 719 fewer than R39+ **before** the missing coherent evaluator conversion, arbitrary exceptional pivots and complete integration. The subtotal is not an executable complete decoder score; root and chart ports are not compatible yet. R48 is not promoted over R39+.

## Exact recursive inverse and measured phase credits

For a quadratic tower element x, Norm(inv(x))=inv(Norm(x)), including inverse-zero mapped to zero. Once inverse components have been computed, the remaining norm word equals Norm(output). X-measure/reset that word and pay its outcome-dependent quadratic phase directly with Clifford gates on the retained output. There is no second nonlinear norm XOR. The standalone inverse CCX changes GF(64) 33→27, GF(4096) 159→126; all 4,096 inputs and phases were checked.

The value-only inverse now uses 66 CCX at GF(4096), compared with 87 before, and preserves explicit nested credits for every old component erased. A phase-only inverse can settle those credits on the reconstructed original norm rather than run an extra exact inverse. Recursion settles credits on the same tower operands from the same namespace. The exact extension division is 504→399 CCX; the paired forward-division/reverse-multiply variant repays both ledgers. Every debt-carrying transform must be contained in a compute/diagonal/use/uncompute composition; it is not an independent phase-clean transform. The R47 defaults are unchanged.

## Shared 889-qubit projective chart

Synthesis already uses the low carry word as polynomial scale and retains the high carry word. Previously the half-Bézout stage required a separate known-one word, which would take integrated width to 900. Instead use the existing high carry A as a nonzero projective Bézout seed. If D=a²+x b² has arbitrary nonzero leading coefficient, then the chart equations are p*a+q*b=A, so (x p²+q²)*D' = A² mod D. The normalized error at a root r is N(r)*(r p(r)²+q(r)²)/(A² r U(r)). This identity was independently checked at all 2,240 actual error sites. It is not a native normalized-evaluator construction. A=0 and nongeneric Euclid drops remain refused. The output D bank is temporarily re-encoded as p,q and gcd scaffold. The integrated KMB instead marks two chart bit products, returns all syndrome bits and restores scratch exactly. Layout uses the actual remapped synthesized polynomial registers, not an assumed sum of separate widths.

## Variable-leading root and shared normalization

The additive recursion now includes all 36 locator coefficients in its own truncated polynomial basis, while the evaluator keeps 35 coefficients. This removes the need to normalize the locator to monic simply to test its roots. The original runtime masks can be transformed classically: if evaluator R=N/D' mod D, then the target amplitude is R(r)/(r U(r)), and this fixed multiplicative shift is transferred to the trace-dual mask. No change to the DQI phase objective; no quantum gates needed for this fixed field-mask transform. The actual 863-wire root KMB used host-normalized projective inputs and 4,095 independent masks per shot. It does not construct R.

A new shared half-degree word-level normalization solves two RHSs using one inverse of a modulo b. Write N=n0²+x n1² and solve a*t_j=n_j mod b. Then r0=quotient(n0+a*t0,b)+x*t1, r1=quotient(n1+a*t1,b)+t0. R=r0²+x*r1² satisfies R D'=N mod D. The 128 fresh real syndrome-derived cases agreed with full derivative Euclid, including all 4,480 actual root amplitudes and random masked phases; nontrivial field products 427,957→391,244 (8.58%), inversions 2,559 unchanged. These are host arithmetic counts, not CCX or integrated gate costs. To integrate, modular solves must be lowered in-place without a second bank of locator coefficients; the projective seed must be handled without a hidden copy.

## Zero-chart flag information

The prior radix coding assumed independently possible projective heads. Each actual head comes from a finite node value under an invertible prefix Möbius map; its one excluded projective output is the image of input infinity. If that excluded symbol is finite, reuse it to encode actual infinity; if it is infinity, use the whole finite alphabet directly. Decoding the earlier heads reveals the excluded symbol at the next node. Thus all 35 actual heads fit **840 bits**, not 841 or 875. All 90 historical zero-chart cases (including deliberately forced zeros) yielded exact encoding, decoding and inverse chart reconstruction; 3,150 symbols, 852 infinities. Actual 24-bit local encode/decode gates tested all 3,150 supplied excluded symbols and exhaustive 2-,3-,4-bit valid inputs, zero phase/restoration errors. The 73-wire local kernel requires the excluded symbol and finite indicator already available, 70 CCX each direction. Computing that excluded symbol coherently from prior heads within 889 total wires and solving the exceptional synthesis failures remains unresolved. No dynamic full-decoder-width claim.

## Related research

Reviewed historical [Ballet and Pieltant, binary-field tensor rank (2010)](https://arxiv.org/abs/1003.1864), [Ballet et al., projective-line interpolation multiplication (2020)](https://arxiv.org/abs/2007.16082) and [Randriambololona, prime gaps and finite-field tensor rank (2018)](https://arxiv.org/abs/1801.01055). These motivate alternative multiplication tensors and arithmetic-geometry search. They do not prove a new rank below our existing rank-99 GF(2^24) or rank-42 GF(4096) decomposition. The measured R48 reductions above come from exact measured cleanup and projective layout, not a new scalar tensor rank claim.

## Reproduction and artifacts

All scripts in scripts/benchmark_r48_*.py; exact receipts and source-independent expected phase masks in benchmarks/r48. Original Kickmix SHA-256 c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e (user-provided verifier, not redistributed). Use Python 3.13 + NumPy for native KMB export. Example:

    PYTHONPATH=src:.:<official>/kickmix python3.13 scripts/benchmark_r48_kickmix_integrated.py /tmp/r48-native
    PYTHONPATH=src:.:<official>/kickmix python3.13 scripts/benchmark_r48_kickmix_projective_root.py /tmp/r48-native

Full generated binaries delivered separately in compressed form; the raw and gzip hashes and byte counts are retained in binary-manifest.json. Both are explicitly research modules, not the complete decoder, not a competitive submission, and not hardware measurements.
