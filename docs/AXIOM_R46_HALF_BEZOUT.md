# R46 continued: characteristic-two half-Bézout locator chart

**Experimental stage only; no default routing change or complete decoder promotion.** The measured R46 extraction and root stages are unchanged. This work creates and restores a genuinely reversible 35-degree locator Bézout chart with the evaluator bank retained. It does not yet compose into a coherent normalized evaluator or the full root scan because the locator coordinates are temporarily replaced by the Bézout chart and final Euclidean scaffold. Monic normalization of the synthesized locator and numerator is word-level in the benchmark, not an emitted stage. Zero pivot and nongeneric degree drops remain out of scope.

## Primary-source research, all years

- Kaye and Zalka, [Optimized quantum implementation of elliptic curve arithmetic over binary fields (2004)](https://arxiv.org/abs/quant-ph/0407095), addresses reversibility and space of polynomial Euclid in binary fields.
- Amento, Roetteler and Steinwandt, [Quantum binary field inversion (2012)](https://arxiv.org/abs/1209.5491), studies field inversion in representations with inexpensive squaring. Our measured tower approach is independent, not a reconstruction of their circuits.
- Van der Hoeven, [Optimizing the half-gcd algorithm (2022)](https://arxiv.org/abs/2212.12389), motivates using polynomial-product structure rather than repeated schoolbook updates; its asymptotic FFT algorithms are not claimed here.
- Khattar et al., [Verifiable Quantum Advantage via Optimized DQI Circuits (2025, revised 2026)](https://arxiv.org/abs/2510.10967v2), explicitly studies reversible EEA and implicit Bézout coefficient access in DQI. Our construction is a separate fixed generic-degree in-place chart, not their complete decoder or an implementation of their full EEA.

## Exact characteristic-two algebra

For odd degree `m=35` and monic squarefree locator `D(x)`, the coefficientwise GF(4096) square-root map splits `D=a²+x b²` into two degree-at-most-17 polynomials, with `b` monic. In characteristic two `D'=b²` and `gcd(a,b)=1`. Given `p a+q b=1`, squaring and reducing modulo D yields

`(x p²+q²) D' ≡ 1 (mod D)`.

The Bézout pair therefore represents an inverse derivative without allocating a separate 35-word inverse polynomial. For the actual R45 rational numerator N and fixed node polynomial U, the word-level recovered error at a root r is `N(r)*(r p(r)²+q(r)²)/(r U(r))`. This remaining normalization is not gate-lowered here. The paired p,q representation occupies the same order of space as the original D bank.

## Reversible layout and arithmetic

The degree path is one equal-degree division followed by generic degree-one quotient steps down to a nonzero constant gcd. For `A=q B+R`, use the highest one/two words of A to hold quotient coefficients, and use only lower A words as targets of reversible XOR multiplication by B. Swap **logical word lists** to continue with B,R. All leading denominators are nonzero on the declared promise. The final linear remainder and scalar gcd remain in the scaffold.

Starting from `g=0*A_final+1*B_final`, process quotients in reverse order. If current coefficient pair is `(p',q')`, then `g=p' B+q' R=q' A+(p'+Q q') B`. Use the old smaller p' bank as the low targets for the product with Q, and convert the released quotient words into the new high coefficients by multiplying with the nonzero leading coefficient of q'. This is the exact inverse operation of the quotient transform. Reversing the entire sequence reconstructs the original quotient transcript and then restores the original locator. Scale the output p,q by `g^-1` in a final batch, undoing this scaling first during restoration. There is no multiplication with overlapping source/target wires; the layout is checked for disjointness and coverage.

Resource allocation: 35 locator words + 35 untouched numerator/evaluator words (840 qubits); one known monic lead word and one known Bézout base-one word (24 qubits); one shared field reciprocal word and one reusable scratch word (24 qubits). **888 addressed qubits**. A scalar baseline reuses the inverse slot for scratch and has 876 addressed qubits. The integrated high-water mark with extraction, synthesis and root scan is unverified.

### Optimization ladder

1. Baseline uses an independently invertible scalar in-place field inversion per scale (preserving the multiplier and repaying each measured product debt).
2. Shared reciprocal route computes one out-of-place inverse per quotient/synthesis step, reuses it across both scalar scales, and erases it by HMR with exact inverse-phase repayment.
3. For n>=4 low target coefficients, replace `2n-1` scalar products by `n+1` exact Lagrange products. At each fixed interpolation point, reversible linear frames evaluate both source polynomials in existing pivot words; a target-column frame routes a single rank-42 GF4096 multiplication into the Lagrange coefficient vector and then restores every other source/dirty-target coordinate. This removes nonlinear gates but can increase CX. The compact out-of-place field inverse uses the identity `Norm(inv(x))=inv(Norm(x))`, measures the temporary inverted norm after the inverse output is formed, and pays its norm phase on that output, avoiding the redundant norm recomputation. Zero is mapped to zero in this primitive, tested over all 4,096 field inputs.
4. Combined-only deferred cleanup stores the forward reciprocal HMR debt in a LIFO ledger. Upon reverse re-creation of that exact inverse, it pays the forward debt as conditional Z before the inverse is used; the reverse cleanup still independently settles its own HMR debt. It is exact for compute/diagonal-use/uncompute on the unchanged chart, but **not** a standalone phase-clean forward stage. Forward/reverse must share the same Emitter and classical outcomes; missing/mismatched ledgers are rejected. The paired oracle has not yet been implemented.

## Independent native emitted gate replay

`PYTHONPATH=src python scripts/benchmark_r46_half_bezout.py --cases 64` uses 64 fresh planted full-weight error patterns, actual R45 extraction+synthesis word-level reference, and monic normalization of N,D. All 64 patterns accepted the extraction and the fixed Euclid degree promise, with no refusals in this panel. Every tested Bézout output agrees with an independent classical extended Euclid, the modular inverse relation was verified, and 2,240 actual root error values recovered by the identity above. The full emitted gate streams were passed to independent `r46_bezout_native_replay.cpp`, which implements its own bit-sliced X/CX/CCX/SWAP/HMR/conditional phase interpreter and RNG. It compares all intermediate normalized p,q values (for standalone clean routes), untouched numerator words, clean scratch, final restoration and signed phase. The combined deferred route was replayed as one stream with a shared measurement namespace; no intermediate phase-clean claim.

| Actual full-size chart, forward + inverse | Addressed width | Static CCX | CX | HMR | Phase/restoration errors |
|---|---:|---:|---:|---:|---:|
| Naive scalar |876|117,780|1,320,385|14,400|0/0|
| Shared inverse |888|67,410|992,175|4,920|0/0|
| Interpolation + compact inverse |888|48,804|2,038,857|5,760|0/0|
| Combined deferred inverse debt |888|**46,074**|2,004,312|4,920|0/0|

The best combined route saves **60.88%** of the nonlinear gate count of the matched naive scalar baseline (but increases CX and uses 12 more addressed qubits). Standalone phase-clean optimized forward/reverse costs 24,402 CCX each. The combined gate-stream SHA256 is `0292a54cc16fe85a01e1bebf6d172c069807e9eb99eb4af1ebae7354eb431bbf`. Full counts and all gate-stream digests are in `benchmarks/r46/half-bezout-native.json`. At the original R46 partial-core subtotal of 232,407, this hypothetical standalone budget addition gives 278,481 and leaves 38,726 CCX-equivalents to the R39+ static count 317,207. **These stage totals are not a composed decoder cost**: the necessary simultaneous root/evaluator coordinates, synthesis and width/official scoring remain unverified. Conditional Clifford phase control lowering into competition KMB is not done.

Four focused tests pass: exhaustive compact inverse on all 4,096 field elements; arbitrary dirty-target interpolation products at lengths 4,8,16; smaller generic chart and deferred signed restoration; repeated-root/missing phase-ledger rejection and an independent residue identity. Tests use exact field arithmetic, no approximate equality.

## Alternative derivative-free direction: exact residue functional (word-level)

For monic squarefree D of degree m splitting into distinct roots, Lagrange interpolation gives for any polynomials N,W,

`[x^(m-1)] ((N W) mod D) = Σ_{D(r)=0} N(r) W(r)/D'(r)`.

Proof: each interpolation basis polynomial `D(x)/((x-r)D'(r))` has leading coefficient `1/D'(r)`, so compare the top coefficient of the interpolation of NW modulo D. For DQI's real binary phase, choose W at every nonzero field point to be the trace-dual runtime mask divided by `x U(x)`. Such a global W can be interpolated **classically independent of the quantum locator**; the DQI phase is the field trace of the displayed coefficient. This route would eliminate explicit derivative inversion and the root scan if a sufficiently cheap reversible modular linear-functional evaluator were found. Word-level identity checks passed at degrees 3,5,17,35. No emitted high-degree W modular reduction, classical transfer cost, integrated width or comparative gate cost is claimed. It is not currently a replacement for the root scan.
