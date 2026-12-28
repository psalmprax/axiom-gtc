# AXIOM R29 — Exact phase congruence, native connectivity and measurement compiler

R29 preserves R28's published tree as the incumbent. This pass addresses three distinct gaps: fault-tolerant T-resource optimization rather than only CX/depth; connected-device topology rather than only all-to-all logical gates; and actual modeled fidelity rather than ideal resource counts alone. R27 QEC remains separate. No hardware run or universal superiority claim.

## 1. Exact modulo-8 phase geometry: independently compared

24 additional 4–6 active-bit complete phase/affine circuits (eight per size, dense, sparse and hidden identity instances). All 24 minimum odd-coefficient counts are **certified within the specified phase-polynomial grammar**; 33,554,960 exact syndrome-coset members enumerated. The largest single search took 0.55 s on the evaluation CPU, excluding synthesis and external verification. The old R28 parity networks and two independent PyZX 0.10.9 optimizations (`phase_block_optimize`, `full_optimize`) were evaluated under the same Clifford+T resource accounting, with complete Qiskit matrix comparisons.

| Objective (separately selected routes) | R28 | R29 | Stronger tested PyZX |
|---|---:|---:|---:|
| T/TDG count | 317 | **169** | 172 |
| CNOT count | 643 | **382** | 500 |
| Clifford+T depth | 900 | **490** | 630 |

- Versus R28: T 15 wins/9 ties, CX 23 wins/1 tie, depth 22 wins/2 ties.
- Versus stronger PyZX per objective: T **2 wins/22 ties**, CX **22 wins/2 ties**, depth 22 wins/1 tie/**1 loss**. The different objective winners need not be the same circuit. No external refusal in the small panel.
- 501 route receipts, max projectively aligned full-matrix element discrepancy 3.24e-15. Repeated controls/variants are receipts, not counts of distinct mathematical proofs.
- 46.69% fewer T gates than R28 on this panel; 40.59% fewer CNOTs, 45.56% lower depth. Relative to PyZX: 1.74% fewer T, 23.6% fewer CX, 22.22% lower depth. This is a useful exact phase-grammar result, not a proof of globally minimal Clifford+T circuits or a general fault-tolerant architecture.

### 64 and 128 wires: factorized exact phase minima

Fixed 4-input-bit phase factors, each containing hidden identities plus a nontrivial retained phase law. Terminal affine map **couples factors**, so we do not merely execute isolated circuits. R28 comparators include its best phase-prefix factor network and the earlier R23 diagonal walk followed by the same terminal affine map. R29 optimizes each factor's odd support exactly, synthesizes the resulting parity routes, then realizes the same terminal map.

| Metric | Old 64-wire | R29 64-wire | Old 128-wire | R29 128-wire |
|---|---:|---:|---:|---:|
| T gates | 194 | **46** | 384 | **96** |
| CNOTs (best previous count) | 253 | **141** | 509 | **270** |
| Depth (best previous depth) | 29 | **21** | 29 | **18** |

64-wire T reduction 76.29%, 128-wire 75.0%; count reduction 44.27% and 46.95%. All 16 / 32 factors certified in their restricted independent-factor grammar. Exact full affine/phase-congruence signature checked, plus 706/1,026 independent computational-basis and phase-action input checks **per route**. A wide independent PyZX phase-block comparison was attempted but reached the fixed 30-second budget for both widths; neither time-out is a superiority result. No dense 2^128 state or hardware is simulated, and cross-factor borrowing is not excluded by the factor lower bound.

### Mathematical construction

A parity polynomial has phase `φ(x) = (π/4) Σ_m c_m parity(m & x)`, with coefficients `c_m ∈ Z/8Z`. Affine linear output and dirty offset are carried separately. On Boolean inputs,

```
parity(m & x) = Σ(nonempty S ⊆ m) (-2)^(|S|-1) Π(i∈S) x_i.
```

Modulo 8 all degree ≥4 terms vanish. The exact coefficient vector of monomials of degree 1, 2 and 3, together with the retained residual angle dictionary, terminal binary map and offset, is a projective certificate. Equality of multilinear coefficients modulo 8 is exact on all Boolean inputs (Boolean Möbius inversion), not a sampled approximation. Arbitrary angles are preserved as exact supplied dyadic-radian/rational-pi residuals; there is no rounding to Clifford+T.

The T objective is minimizing the number of **odd** parity coefficients. Their binary constraint matrix has one row per nonempty monomial of degree ≤3, one column per nonzero parity; entry is 1 iff the monomial is a subset of the parity. Equal modulo-8 phase laws require the same binary syndrome. Conversely any odd-vector with that syndrome lifts to an equivalent polynomial: cubic terms agree modulo 8; quadratic differences are 0 or 4 and repaired by even pair-parity coefficients (which do not change odd support); remaining singleton differences are even and repaired by singleton coefficients. Thus the exact minimum odd count is the minimum Hamming weight in that binary coset. Enumerate the kernel by Gray code for ≤6 active phase bits (up to 2^22 states); otherwise abstain or factorize, never claim global optimum. All proposed output polynomials independently rechecked. The independent small test exhaustively enumerates all 2^15 candidate odd supports on four bits.

Greedy congruence search also uses parity-subspace identities (`Σ all nonzero parities in a d-dimensional binary span` is 0 or `2^(d-1)` at each input); exact certificate rather than heuristic score decides correctness. Modular passes are integrated with signed symplectic diagonalization of non-diagonal commuting Pauli subspaces and reconciliation of the net terminal Clifford. Exact Clifford-valued pi/2 rotations are promoted, pi rotations reduced to tensor Paulis, and equal rotations merged across their complete commuting barrier. Arbitrary floating-point angles are never rounded to exact Clifford angles. The new whole-unitary routes improve general frozen results modestly; see §3.

## 2. Coupling-aware dynamic routing

12 circuits on line, ring and grid topologies (including the old QFT/QAOA line fixtures). Input placement fixed to identity, **free logical output permutation**, matched to Qiskit SABRE. Standard external controls use three fixed routing seeds, native original spellings, and the tested R28 portfolio; R28 best candidates repeated at additional seeds. R29 retains the incumbent and independently verifies all candidate outputs with zero and two arbitrary coherent inputs, accounting for the explicit output mapping.

| Objective | External conventional | R28 | R29 portfolio |
|---|---:|---:|---:|
| CNOT | 1427 | 1226 | **1164** |
| Depth | 1792 | 1423 | **1288** |
| Synthetic weighted CX + idle proxy | 6362.95 | 5537.55 | **4877.50** |

Against R28, 7 CNOT wins/5 ties, 9 depth wins/3 ties, 9 proxy wins/3 ties; retained incumbent prevents primary regressions. 2,072 total route receipts and 6,216 input checks, maximum aligned error 1.75e-14. CNOT improvement 5.06%, depth 9.49%, proxy 11.92%. Standalone fixed-layout Steiner routing was mostly weaker than SABRE (no aggregate count improvement, one spin-dynamics depth reduction 74->59); it is an optional route, not a general claim. Dynamic routing obtained materially better results: dirty-star 41->31 CX and 48->31 depth; parity lattice 195->169 CX and 180->144 depth; mixed-radix 206->195 CX and 277->253 depth.

A rooted dirty-wire Steiner tree collects parity by XORing each nonterminal child into its parent both before and after accumulating descendants: unknown intermediate values cancel. The root parity is checked by explicit binary linear replay. A remote CNOT along a length-d path uses four sweeps (4d−4 CX for d≥2), leaving all intermediate wires unchanged; runtime certificate checks the full path map. Dynamic placement uses a bounded beam of `(wire permutation, executable gate sequence, per-wire ready time, CX cost, weighted cost)` states, considering direct remote parity collection, swaps from either end of a path, and partial moves. Swaps update the mapping; logical SWAP may be purely virtual when output placement is tracked. Physical two-qubit edges are all validated. The optional restored-output route returns logical wires to their original physical indices; the benchmark uses free output labels. This is a heuristic portfolio, not minimum routing. Edge weights are synthetic symmetric integers, not a device calibration.

### Held-out noise replay

Eight *new* 4–6-wire cases use ideal resource-selected routes and a synthetic calibration risk proxy, then independently evaluated density matrices with held-out arbitrary coherent inputs. Same gate, idle and edge-weight model for both arms. No fidelity outcome used in route selection.

| Noise profile | R28 mean fidelity | R29 mean fidelity | R29 wins/ties/losses |
|---|---:|---:|---:|
| Calibration-known heterogeneous | 0.810259 | **0.833026** | 5/3/0 |
| Shifted edge calibration | 0.799215 | **0.800658** | 4/3/1 |
| Uniform edge noise | 0.825039 | **0.836486** | 4/3/1 |

Mean calibrated infidelity 18.9741% -> 16.6974% (12.00% relative reduction). The shifted dense case actually loses substantial fidelity, and one uniform case also loses; these are preserved. Treat edge costs as a rough modeled scheduling proxy only. Actual device timing, directed calibration, readout/reset, crosstalk, logical error suppression and real fault tolerance remain unverified. No new hardware credit in the rating.

## 3. Complete unitary across the frozen R28 broad panels

| Panel | R28 CX | R29 CX | R28 depth | R29 depth |
|---|---:|---:|---:|---:|
| Frozen 22 | 1269 | **1256** | 1656 | **1643** |
| Ten previous independent | 561 | **556** | 739 | **729** |
| Eight R28 fresh | 400 | 400 | 447 | 447 |

Original R28 portfolio retained. Whole-unitary gains here are incremental (not universal), and the dedicated modulo-8 and topology gains above are separate. New R29 arms independently replayed and all admitted results exact to tolerance.

## 4. Measurement-specific exact compilation, frozen rubric unchanged

**Strict frozen implementation rating 9.340278/10 vs R28 9.315278.** The same observable rubric is unchanged. No added hardware/CI/scalability credit. R29 derives a classical output parity transformation by scanning native gates backward and removing terminal RZ gates, absorbing terminal CX into parity masks, absorbing X into signs, and dropping SX outside the readout support where gates can move past every retained downstream gate (disjoint supports). This preserves every joint-product expectation for arbitrary inputs, not complete unitary action. The independently checked native circuit is measured as emitted; re-transpiling could reinsert unnecessary phases. Public API returns transformed masks and signs explicitly.

| Frozen metric | R28 | R29 |
|---|---:|---:|
| Single CX wins / ties / losses | 129 / 15 / 0 | 129 / 15 / 0 |
| Single depth wins / ties / losses | 135 / 9 / 0 | **144 / 0 / 0** |
| Joint CX wins | 24/24 | 24/24 |
| Joint CX objective aggregate CX | 3046 | **2989** |
| Joint CX objective aggregate max depth | 1961 | **1905** |
| Joint CX objective total gates | 11665 | **11261** |
| Measurement settings | 72 | 72 |

509 new route receipts (including controls), 2,448 product checks, max discrepancy 9.25e-12; 2,887 removed gate occurrences across receipts, not a single production circuit. **Fairness control:** the same terminal-measurement simplification is also applied to conventional routes. Against that stronger measured control the advanced single-readout routes record 111 CX wins/33 ties and 118 depth wins/24 ties/**2 losses**. The joint portfolio has 21 CX wins/3 ties, 22 depth wins/2 ties. Keep stronger conventional fallback where needed. Thus 144/144 represents the frozen comparison, not universal superiority, and terminal simplification itself is a broadly applicable identity.

## 5. Public opt-in APIs and reproduction

```python
from axiom_gtc import full_unitary_r29_candidates, topology_r29_candidates, trim_terminal_readouts
routes = full_unitary_r29_candidates(n, primitives, include_modular_geometry=True)
routed = topology_r29_candidates(n, primitives, edges, weights=integer_edge_costs)
# Each dynamic candidate returns final_layout: logical index -> physical index.
# Map outputs/measurements accordingly or separately restore physical mapping.
trimmed = trim_terminal_readouts(n, native_rows, [(zmask, +1)])
# trimmed.parities is the actual measured signed Z-parity list.
```

The complete unitary routes are projective up to a global scalar phase; a controlled-subroutine embedding must additionally track that scalar. Measured observable route is a separate API. Pure affine factors support up to 256 total wires; exact coset search constrained to six active phase bits in each eligible factor and explicit state cap, full commuting geometry ≤24, closure ≤64. Dynamic placement beam ≤32, lookahead ≤64, program ≤4096. Original/R28 APIs unchanged. Use measured external target-basis/resource selection, not an assumption that all proxies pick global optima.

`benchmarks/topological_modular_r29/` contains all compressed receipts, summary and local regressions. Reproduce with `benchmark_modular_t_r29.py`, `benchmark_wide_factor_t_r29.py`, `benchmark_topological_r29.py`, `benchmark_dynamic_routing_r29.py`, `benchmark_calibrated_routing_r29.py`, `benchmark_closure_r29.py` and `benchmark_terminal_readout_r29.py`; `summarize_topological_modular_r29.py` computes all reported metrics. Qiskit 2.6.3, Aer 0.18.4, PyZX 0.10.9, NumPy 2.5.5. Local regression **90 tests passed and 11 subtests**; final focused R29 run **14 passed** after adding runtime remote-CX certificate and fail-closed factor summary. Hosted CI remains blocked by the previously confirmed GitHub account billing lock; no hosted pass credit. External tool verification is not external AI review.
