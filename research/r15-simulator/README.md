# R15: rank-reduced magic coordinates and exact quadratic Gauss compiler

**Status:** local implementation, independently checked, no GitHub write. Extends verified R14 exact noncommuting circuit basis queries beyond low-treewidth/low-bond cores. This is a bounded exact classical algorithm for Clifford+T/CCZ/CCX circuits with computational-basis inputs. It is not a universal polynomial-time simulator, physical quantum speedup, or a new QEC code.

## Missing connection addressed

R14 symbolically eliminates deterministic gate histories, then contracts free Hadamard paths using a bounded-width phase graph. A dense Clifford quadratic form can exceed graph width even with little genuine non-Clifford structure. R15 separates **binary rank of non-Clifford parity observables** from the rank of the full coherent path space. The former, not gate count or parity support weight, sets its remaining exponential cost. Dense Clifford quadratic phases are integrated analytically using finite Gaussian sums. This admits high-entanglement connected circuits that genuinely cannot fit the previous separator cap.

## Exact mathematical construction

R14-derived terminal chart writes every admissible amplitude as

```
<y|U|b> = 2^(-H/2) sum_f omega^phi(f,y),  omega^4 = -1,
```

where `f` comprises the free Hadamard paths after solving terminal linear equations symbolically in output bits `y`. Phase terms consist of affine Boolean parities and products, including T/TDG, CCZ, and CCX via the exact H–CCZ–H identity. A phase with even single-parity coefficient or a multiple-of-four two-parity product is Clifford quadratic; everything else is classed as magic (conservatively, even if cancellations could reduce it). Select independent free-variable parity masks that span **all operands** of non-Clifford phase terms. If their rank is `k`, a second independently checked affine chart rewrites `f` in terms of `k` active parity values `z`, plus `j = |f|-k` inactive variables `g`. Non-Clifford phases now depend only on `(z,y)`, even if the original T parities were dense over hundreds of paths. Every inactive variable appears only in a Clifford quadratic form.

With parameter vector `p=(z,y)`, write the remaining Clifford phase as

```
phi_C(g,p)/2 = c(p) + sum_i [a_i+2(u_i·p)] g_i
                  + 2 sum_{i<j} J_ij g_i*g_j  (mod 4).
```

`a_i` is an integer modulo 4, `u_i` a binary parameter parity mask, and `J` a binary graph. The executor represents dense `J` by bitsets, not tensor entries. The exact Boolean parity identity `xor(l)=sum(l)-2sum_pairs(l_i*l_j) mod4` builds Clifford single-parity terms, and GF(2) bilinearity builds two-parity products; parameter-only factors remain symbolic. The following **finite local identities** remove all `g` variables.

Odd diagonal (`a` odd):

```
sum_{x=0,1} i^(a*x + 2*x*L) = (1+i^a) i^(-a*L).
```

`L` is the affine parity of neighboring inactive variables and parameters; `-a*L` remains Clifford quadratic mod4. No graph-width barrier arises.

Even diagonal with a neighbor `w` (`a` even):

```
sum_{x,w=0,1} i^(a*x + 2*x*(w xor L) + b*w + 2*w*M)
    = 2 i^(b*(L xor a/2) + 2*(L xor a/2)*M).
```

`x` summation fixes `w=L xor a/2`; integrate the pair, retain a quadratic residual. For an isolated even diagonal, the sum is `2` if `L=a/2`, else exactly zero, giving a residual parameter parity constraint. Thus dense Clifford graph elimination requires no enumeration of the inactive paths and introduces only integer powers of two, factors `(1±i)` and phase updates. These formulas are exhaustively checked over all aggregate Boolean values by an independent exact verifier. The final remaining sum enumerates at most `2^k` active assignments (rank cap applies), evaluates symbolic phases in batches, counts antipodal eighth roots with exact integer arithmetic, multiplies the certified Gauss prefactor, restores the exact original Hadamard denominator and returns canonical `Cyclo` amplitudes. **No floating-point calculation is used in the simulator.**

## Certificate and limits

- Original terminal equations and magic-coordinate rank reduction independently verified by the existing R14 exact linear certificate checker.
- `quadratic_magic_certificate.py` independently reconstructs the quadratic polynomial using explicit unordered edge monomials, not the executor's bitset updates. It checks every elimination row, solved pair, surviving parity constraint, scalar phase and prefactor count, and verifies all assigned variables are removed. A neighbor index speeds verification while retaining explicit edge-set arithmetic. It also checks the finite odd/pair/isolated identities directly in Gaussian integers. Tampered events and prefactors, and checker resource limits, reject.
- Exact public certificate contains terminal forms/replacements, magic rows/replacements, transformed phases, all Gauss events, residual phases/constraints, odd/two counts and the independent checker result. Default route verifies before admission. `max_magic_rank` default16, hard max20; `max_inert` default2048; input gate/H count, arithmetic work, active evaluation work and basis query limits apply. Structural work counts are not process RAM measurements.
- R15 does not solve arbitrary high-magic circuits: a dense complete-CZ graph with 24 independent T parities is refused by both R15 magic-rank cap and R14 separator cap in a focused negative control. It does not expose a full statevector, arbitrary input superpositions, measurements or noisy QEC cycles, nor claim speedup for every admitted circuit.
- The portfolio preserves R14 where new rank reduction is insufficient or fails. A cheap legacy-first preference for high T count with few explicit multiwire phases preserves prior low-width workloads; if legacy refuses it still tries Gauss. It is a routing heuristic, not a proof of fastest method. The former actual R14 64-wire 1,130-gate connected benchmark is retained (128 symbolic outputs identical, both routes select R14, shared-host median 0.7715s new router versus 0.8390s old, no meaningful speed claim). Both routes may refuse.

## High-entanglement evidence and independent reference

Construct an actual circuit with H on all `n=2d` wires, a dense bipartite graph `CZ` phase specified by invertible binary `d×d` matrix `A`, genuine cross-partition T/TDG parity gadgets, H on all wires, and a local reversible CNOT output tail within each half. `A` is built from recorded invertible row operations, so its rank is established constructively. The base graph state's Schmidt probabilities across the halves are exactly `2^-d` (its amplitude matrix is proportional to a binary character Hadamard matrix). Its Fourier amplitude at `(u,v)` is exactly `2^-d (-1)^(u·x*)`, where `A^T x*=v`; the independent reference obtains `x*` from the tracked row operations rather than the R15 solver.

For magic phase function `F(z)` on `k` independent parity axes, its Walsh expansion has at most `2^k` product-Pauli characters with coefficients `c_t`, `sum |c_t|^2=1`. Each character acts as local product operators on the halves. The resulting coefficient matrix has operator norm at most `2^(-d/2) sum|c_t| ≤ 2^((k-d)/2)`. Therefore largest Schmidt probability ≤`2^(k-d)`, hence **final min-entropy ≥ d-k bits**. Local H and local tail preserve this bound. This is not a low-bond MPS construction or entanglement inferred from gate count. The reference expands independent magic T factors (or the explicitly generated dependent parity function using exact small Walsh transform) and evaluates the known graph Fourier shifts independently in integer cyclotomic arithmetic. Every reported comparison is exact `Cyclo` equality, including zero and tiny amplitudes; scaling values by `2^d` is only a display metric.

| Workload | Gates | Magic rank / inactive | Final minentropy bound | Exact queries | Final cold / warm |
|---|---:|---:|---:|---:|---:|
| 64-wire dense graph, 8 T gadgets | 1,277 | 8 / 56 | 24 bits | 128 | .0503 / .0226 s |
| 128-wire dense graph, 8 T gadgets | 3,702 | 8 / 120 | 56 bits | 128 | .1767 / .0291 s |
| 256-wire dense graph, 8 T gadgets | 11,567 | 8 / 248 | 120 bits | 128 | .8525 / .0508 s |
| 128-wire dense graph, 62 T gadgets | 10,351 | 6 / 122 | 58 bits | 128 | .1775 / .0289 s |
| 256-wire dense graph, 62 T gadgets | 25,535 | 6 / 250 | 122 bits | 128 | 1.1081 / .0380 s |

All five R14 default-resource baseline routes refuse, either phase construction cap or separator work/width cap. For the dependent 62-gadget cases, distinct wide parities are deliberately chosen from six independent masks, coefficients vary T/TDG, the actual phase function uses all eight roots and is not an identity. R15 contracts just 64 active assignments while analytically integrating 250 inactive paths on 256 wires. Independent Walsh reference confirms all 128 amplitudes at each size: 128/128 nonzero for 128 wires; 36 nonzero and **92 exactly zero** for 256 wires, rather than a numerical underflow. The 256-wire eight-gadget case has 128 nonzero exact reference values. The entropy bounds refer to the final state, not just intermediate graph preparation.

## Independent high-amplitude echo

Prepare the same dense invertible graph state `V=D H_all`, apply eight dense X-parity rotations (noncommuting with D), and uncompute `V†`. The state after V is maximally entangled across halves, entropy `d` bits. The final state is not asserted maximally entangled. For independent exact reference, each rotation is expanded into a sum of identity and Pauli `X^m`; `V† X^m V=(-1)^q(m) X^(A_full m) Z^m`. This identity follows directly by substituting the graph phase `q(w+m)+q(w)` and then conjugating by H. The reference builds a sparse dictionary of exact Gaussian/cyclotomic coefficients from these conjugated Pauli actions; it is not a second Gaussian path integrator.

128-wire echo has **6,338 gates**, intermediate 64-bit entanglement, 1,084 free Hadamard paths reduced to magic rank 8 plus **1,076 analytically integrated**. It matches 120 exact nonzero amplitudes with magnitudes .015625–.530790 and eight independent exact zeros. R14 default cap refuses. Final cold .85073s, warm .21556s. This high-amplitude panel rules out interpreting the graph results as only vanishingly small floating outputs. 16 and 64 wire echo controls also match exactly.

## Measured speed and regression

`selected-timing.json`: matched full portfolio routing and independent certificate verification, identical 16-wire/164-gate dense graph and 128 exact amplitude queries, three interleaved repetitions on the same shared CPU host. R14 median 1.179566585s; R15 median .009122846s = **129.30×**. Slowest new relative to fastest old gives **105.66×**. All 128 symbolic cyclotomic values match R14 and independent graph reference. Earlier direct-engine benchmark 12-wire was ~5.1× and 16-wire ~62.65×, not used as the full-routing headline. Host variation recorded. There is no comparison claiming quantum advantage or general speed dominance.

Eight focused tests: 48 fresh mixed-gate exact full-state comparisons (arbitrary computational initial, H/T/CX/CZ/CCX/CCZ/Y/SWAP); exact local identity checks and odd/pair/isolated branches; transcript/prefactor corruption and work-cap controls; dense dependent magic rank; high-magic cap and R14 fallback; big-integer and unreachable exact cases; public CLI; dense high-magic both routes refuse. Root independently checked 24 mixed random 4–7 wire circuits and 32 inverse-control input basis states, separate receipt. All local tests pass.

## Replay

Copy four overlay modules onto verified R14 GTC source snapshot. Run from checkpoint root (or adapt previous directory path if already extracted):

```sh
cp -a AXIOM-R14/axiom-gtc-r14/src r15-replay-src
cp r15-simulator/overlay/src/axiom_gtc/*.py r15-replay-src/axiom_gtc/
PYTHONPATH=r15-replay-src python r15-simulator/run-tests.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r15-replay-src python r15-simulator/benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r15-replay-src python r15-simulator/dependent_magic.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r15-replay-src python r15-simulator/final_benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r15-replay-src python r15-simulator/selected_timing.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r15-replay-src python r15-simulator/fallback_benchmark.py
PYTHONPATH=r15-replay-src python -m axiom_gtc.quadratic_magic_cli r15-simulator/example.json
```

`graph-receipt.json`, `echo-receipt.json` and `dependent-magic-receipt.json` record exploratory timings before the optimized explicit verifier neighbor index. `final-receipt.json` repeats representative cases using final optimized verifier (same symbolic exact references). `fallback_benchmark.py` imports the exact previous R14 benchmark generator from `AXIOM-R14/r14-simulator`. No new package, binary or external source needed beyond existing R14 dependencies and NumPy.
