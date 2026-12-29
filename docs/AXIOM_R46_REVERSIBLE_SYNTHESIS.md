# R46 reversible projective polynomial synthesis (generic chart)

**Actual measured stage, not a complete decoder.** R39+ remains the frozen complete benchmark (317,207 static costed gates; 900 qubits). The exact R46 synthesis pair at width 889 costs 70,887 CCX when forward measurement debt can be repaid during inverse restoration. This leaves 13,913 CCX after the previously measured R46 extraction and root-stage subtotals, but derivative/error-value normalization and unified layout/control export are not included. The root stage requires a monic locator and genuinely normalized evaluator, whereas this synthesis pair is projectively scaled. Combining gate counts is a planning comparison only.

## Algorithm and width

For head polynomial P of degree 1 and fixed irreducible q_i=x²+x+κ_i, the projective continuant step is `(N,D) -> (D,q_i N+P D)`. Use in-place monic division, storing old D as `(R_D,Q_D)` with `D=q_i Q_D+R_D`. The next polynomial's quotient is `N+quotient(PD/q_i)` and its remainder is `P D mod q_i`. Thus the original two-word head can be overwritten by multiplying it in K=GF(2^24) by the existing two-word remainder of D, without retaining a separate head or allocating a new D-evaluation bank. Reverse divides this same head by the unchanged D remainder and restores the original quotient. All local remainders must be nonzero.

A straightforward quotient multiplication uses k-point evaluation of P*Q_D plus one product of the linear leading coefficients p1*r1 (except k=1). The improved route instead interpolates `P(x)D(x)/q_i(x)` at k base-field points; once the new remainder R is available, add the interpolation of `R(x)/q_i(x)`. In characteristic two their sum is exactly `(PD+R)/q_i`, of degree <k. The second interpolation is a free (in CCX cost) linear map, eliminating the extra product. Inputs and outputs are packed directly into parity tensor factors; no separate evaluation qubits.

Width fix: choose initial N equal to a=low 12 bits of the existing extraction carry, rather than allocate a new constant word. Multiply the terminal head polynomial by a before synthesis. Every resulting N and D has the same nonzero scale a, and the carry high word is preserved. The inverse recovers the original low carry and terminal head. **a=0 is refused**, as are zero synthesis remainder charts; no dynamic implementation for these cases is claimed. Layout has 840 head wires +24 carry wires +25 scratch=889, matching R46's generic extraction width. The arbitrary layout is returned by `layout(m)` and must be mapped in downstream normalization.

## Paired deferred phase ledger

Forward in the compute–diagonal-mark–uncompute route, multiplication writes the result in a clean bank, swaps and HMR-erases the old operand. HMR adds a sign depending on the classical measurement outcome and erased old operand. Record every outcome ID in a forward debt dictionary, indexed by head, and leave the sign pending. The reverse scale division reconstructs that original operand at an exact point in the same coordinate basis; pay the stored sign with classically controlled Z gates on that recovered operand, before changing its coordinates. The reverse division separately pays its own phases using existing R45 measured arithmetic. The terminal scalar pair similarly restores and repays. All 840 forward outcomes are consumed; forward alone is *not* a zero-phase channel. Use the same emitter/classical namespace and preserve outcomes across the central diagonal use. The route is invalid if old operands cannot be reconstructed or if a non-monomial intermediate mixes basis states. It is not a blanket permission to discard HMR phases.

## Actual tests and resources

Fresh 64 full-weight, 35-root syndrome cases (seed 464620) compared against independent R45 word-level rational recovery and explicit polynomial recurrence. No chart refusals in this panel. For the standalone stages every forward output matched, then independently seeded inverse replay returned every head and both carry words and all scratch, with no phase errors. In the debt route, separate forward value replay observed pending phase in 32 of 64 lanes; a combined single-stream forward + actual diagonal CZ on two output polynomial bits + inverse replay restored all wires and matched the independent expected CZ sign, with no phase errors. No synthesized output or HMR outcome is discarded from the test.

| Stage | Forward CCX | Reverse CCX | Total CCX | Width |
|--|--:|--:|--:|--:|
| Standalone quotient/remainder |43,914|43,914|87,828|889|
| Improved projected quotient |42,447|42,447|84,894|889|
| Paired debt ledger |28,440|42,447|70,887|889|

Raw gate receipts include CX, SWAP, PCX, PZ, PCZ, PCZB and HMR counts. In debt route forward HMR=840, reverse HMR=4,374, forward CX=14,233,254, reverse CX=14,623,172. The increased linear cost of interpolation and classical reaction depth are not ignored; no physical speed or official KMB claim. The three stage receipts are `benchmarks/r45/r46_synthesis{,_optimized,_debt}_receipt.json`.

Reproduce `PYTHONPATH=src:. python -B scripts/benchmark_r46_synthesis.py --cases 64` with optionally `--optimized`, or `--optimized --debt`. Tests `PYTHONPATH=src:. python -B tests/test_r46_synthesis.py` cover positive routes, independent quotient tensor basis coefficients, debt validation, signed marker and explicit refusals.

## Mathematical context

Classical finite-field evaluation/interpolation is well established; see Harvey, van der Hoeven and Lecerf, [Faster polynomial multiplication over finite fields](https://arxiv.org/abs/1407.3361), submitted 12 July 2014, asymptotic bit-complexity algorithms, not reversible CCX counts. Khoruzhii et al., [Tensor Decomposition for Non-Clifford Gate Minimization](https://arxiv.org/abs/2602.15285v2), describes bilinear tensors in disjoint registers. Here the exact quotient/remainder factorization and debt-ledger stage are derived directly from the existing R45 recurrence and actual gate primitives; no external claim substituted for its emitted resource count. Search also identified Giorgi et al., [Fast interpolation and multiplication of unbalanced polynomials](https://arxiv.org/abs/2402.10139), which concerns variable coefficient bit-length and classical bit complexity, not this fixed-degree reversible budget; not imported. No claim that these bounded improvements constitute a new universal arithmetic theorem.
