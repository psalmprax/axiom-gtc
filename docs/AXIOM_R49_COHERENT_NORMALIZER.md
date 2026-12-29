# R49: actual coherent generic projective evaluator normalization

**Experimental generic full-weight module, not a promoted complete decoder.** This module maps the synthesized polynomial data `(D,N)` to `(D,R)` where `R=N/D' mod D`, in the exact existing R45/R48 signed measured gate IR, then reverses it. It does not import a host-normalized evaluator into the circuit. The locator may have any nonzero leading coefficient; no monic scaling is needed. The fixed generic Euclid degree profile is a genuine precondition; exceptional/low-degree locators remain unsupported by this emitted circuit.

## In-place shared RHS solver

For odd degree m=2n+1, in characteristic two write D=a²+x b² and N=n0²+x n1². Divide n0 by b, retaining scalar quotient k and n-word remainder. Reduce a modulo b while retaining the scalar quotient in the old leading a word. We need t_j=(a^-1 n_j mod b), and then r0=floor(a t0/b)+k+x t1 and r1=floor(a t1/b)+t0. Output R=r0²+x r1². Both n-word RHSs share the same Euclidean divisor representation.

For a generic step with modulus B degree d, multiplier A degree d−1, divide B=qA+C and each RHS N=SA+T. Recursively solve U=C^-1 T mod A (d−1 coefficients). Then the modular solution is Q=S+floor(B U/A)=S+q U+floor(C U/A). Quotient coefficients q0,q1 occupy B's old highest two words, and S occupies N's old high word. Compute the truncated reversed series C/A in the C bank, and evaluate the triangular convolution in place: the output Q_{i+1} has diagonal term q1 U_i plus terms depending only on higher U coefficients; Q0 has diagonal S. Restore C from its series, and reverse the polynomial division to recover original B. All module transformations are reversible with two 12-bit scratch words, and every HMR debt is settled.

At the top, generate the reversed ratio a/b in the a bank, and combine `(t0,t1,k)` by the unit triangular convolution in the alternating high-to-low order `(t1_high,t0_high,...,t1_0,t0_0,k)`. Restore a from the ratio. Fixed swaps remap into original N word positions. Square all polynomial coefficients to return to the original basis. Reverse uses inverse operations in opposite order.

Input layout is full D (m+1 words), N (m words), 24 scratch wires. 876 addressed qubits at m=35, or 888 including the unchanged high carry required by synthesis; `synthesis_wire_map` maps these onto the original 889Q synthesis layout and leaves carry high plus one spare wire untouched. `mapped_gates(m,builder,reverse=False/True)` is the integration port.

## Exact measured arithmetic and interpolation

A direct scalar route and divide-and-conquer projected low-product route are independently emitted. Divide-conquer lower triangular maps compute disjoint source-prefix to target-suffix cross products. An exact polynomial multiplication uses fixed interpolation points and reversible source/target coordinate frames and rank-42 GF4096 products; dirty target contents and all source operands are restored. Direct small rectangles retained when cheaper. The R48 compact inverse/phase credits are used in each scalar scale. CX can increase substantially while reducing nonlinear gates.

## Native independent replay

`PYTHONPATH=src:. python scripts/benchmark_r49_normalizer.py --cases 64` generates actual R45 extraction/reversible-synthesis-reference projective N,D from 64 fresh weight-35 error patterns. It compares with both independent full derivative modular inversion and R48 shared half-degree word-level solver; all 2,240 actual root error amplitudes agree. All 64 accepted directly (no degree or extraction refusal on this panel). Independent native C++ signed replay of every emitted gate (`r46_bezout_native_replay.cpp`) verifies D and output R exactly, clean scratch, phase and inverse restoration. Forward and inverse have fresh HMR outcomes. Receipt `benchmarks/r49/normalizer-native.json` contains gate stream hashes and resource histograms.

| Actual full-size module | Width | CCX forward | CCX reverse | Total | Phase/restoration errors |
|---|---:|---:|---:|---:|---:|
| Direct scalar triangles |876|228,114|228,114|456,228|0/0|
| Scratchless divide-and-conquer interpolation |876|160,578|160,578|321,156|0/0|

The optimized route cuts 29.61% of CCX relative to exact matched direct route, but CX increases from 6,806,628 to 12,273,186. HMR count 25,524 unchanged. This **replaces**, not adds to, the isolated 45,234-CCX R48 half-Bézout chart. On the R48 generic extraction+synthesis+root subtotal of 271,254, it would give a planning total 592,410 CCX. It is not currently competitive with R39+ 317,207 static Toffoli-like gates. Actual complete integration, exact original KMB lowering and exceptional pivot support are separate work. The series-normalized option is a further experimental route validated in smaller and full-size signed Python replay; a separate native receipt will follow.

`PYTHONPATH=src python tests/test_r49_normalizer.py` passes exact projective forward and inverse controls and exceptional/port checks.

## Telescoping normalized series and direct coupled convolution

A stronger exact coordinate avoids recreating the local quotient series on every unwind. For generic B degree d, A degree d−1, let `V_d=rev(Q_d)/rev(B) mod t^d`, where `Q_d=A^-1 N mod B`, reversal retains allocated coefficient width, and `B=qA+C`, `N=SA+T`. The previous solution `Q_{d-1}=C^-1 T mod A` gives

`rev(Q_d) = rev(B) rev(Q_{d-1})/rev(A) + S t^(d-1) mod t^d`.

Thus `V_d[:d-1]=V_{d-1}`. Write `a_j=rev(A)_j`, `q1=B_lead/A_lead`. The new last coefficient is

`V_d[d-1] = (S/q1 + Σ_{j=1..d-1} a_j V_{d-1}[d-1-j])/A_lead`.

Store that coefficient in the retained S word, recurse in its original low words, and undo each divide/multiply/XOR on the reverse path. At d=1 the series is N/(A0 B_lead). This telescopes all per-level ratio reconstructions, leaving only two shared RHSs and the quotient/remainder transform. One top-level truncated product by rev(B) followed by word reversal can recover original t0,t1. This route is `series=True`.

The direct coupled form eliminates even the top series-to-quotient conversion and the final a/b ratio. Let `V0,V1` be the final two series; `A=rev(a)`, `B=rev(b)`, `Tj=rev(t_j)=B Vj mod t^n`. The normalized half-polynomials obey

- `rev(r0) = (B V1 mod t^n) + t(A V0 mod t^n) + k t^n` (reversal length n+1),
- `rev(r1) = A V1 + B V0 mod t^n` (reversal length n).

The two-channel map is block triangular in interleaved series coordinates. Its diagonal scales are both B0; the same-index lower coupling is A0. Process coefficient blocks high-to-low so every lower source block remains unchanged, and apply four disjoint projected convolutions for each cross-block pair. The final top coefficient k receives its dot product before any source changes. The reverse order restores all original series coordinates. This is the `series=True,direct_series=True` route. No additional locator coefficients or quantum workspace are needed.

For compute/diagonal/use/uncompute only, `defer_cleanup=True` additionally repays the forward reciprocal's measured inverse phase when the exact original inverse is reconstructed on reverse. The same Emitter and classical measurement-event IDs must span both calls. The forward stage alone has unsettled phase debt; exact standalone forward requests use `defer_cleanup=False`. The native marker uses an independently predicted nontrivial CZ of normalized evaluator bits between the two calls and checks its signed result and full restoration. Missing/mismatched phase ledgers fail closed. No gate was removed on the basis of random samples.

`PYTHONPATH=src:. python scripts/benchmark_r49_normalizer.py --cases 64 --series-only` produces `benchmarks/r49/normalizer-series-native.json`. Identical extraction-derived projective test panel, zero refusals, 2,240 independently checked root values, and all exact native signed comparisons pass.

| Actual full-size module | Width | Paired CCX | Paired CX | Paired HMR | Phase/restoration errors |
|---|---:|---:|---:|---:|---:|
| Baseline direct triangles |876|456,228|6,806,628|25,524|0/0|
| First projected interpolation |876|321,156|12,273,186|25,524|0/0|
| Telescoping normalized series |876|153,612|5,773,070|11,628|0/0|
| Direct two-channel series coupling |876|136,704|4,374,182|10,656|0/0|
| Combined deferred reciprocal cleanup |876|**133,140**|4,323,530|9,198|0/0|

The strongest variant saves 70.82% CCX vs the direct scalar baseline and 58.55% vs the first interpolation route. Its combined gate stream SHA256 is `3f7c386087476e5e3a3dfe2240570933beb4d46e1a5b89adac3d6a34d4137c79` (includes one diagonal CZ test marker). The native expected phase mask was `2306111575674618048`. The chosen new route is `mapped_gates(m,builder,series=True,direct_series=True,defer_cleanup=True)` under the signed paired contract. The exact standalone phase-clean cost is 136,704. With the R48 extraction+synthesis+root subtotal 271,254, the former planning subtotal is 404,394 CCX, still above both the 317,207 strict benchmark and the approximate 889Q score-normalized threshold. No promotion claimed here. The parent integration may use additional exact improvements and official named KMB evaluation; those are outside this module's standalone receipt.

There is a specific implementation obstacle beyond reciprocal cleanup: the current normalized-series solver's two RHS low updates and two RHS dot products need 544 rank-42 field products per direction for n=17 (22,848 CCX each direction), and its current Euclid quotient/remainder divide/restore contributes 12,768 CCX per direction even with low-product interpolation. This subtotal alone exceeds the ~53.8k paired normalization allocation at 889Q. This is a count for the selected recurrence and tensor route, **not an absolute mathematical lower bound** on all normalizers. A fundamentally different coupled transform, half-GCD/Bezoutian structured factorization, or phase-only residue evaluation is needed for competitive cost. No unimplemented fraction-free or rank reduction is credited.
