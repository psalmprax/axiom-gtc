# AXIOM R28 — Global affine/symplectic frontier

R26 and the R27 QEC/native-kernel work remain unchanged. R28 is an opt-in whole-unitary compiler portfolio with exact projective transformations. It does not assume clean ancillas, measure intermediate state, or discard information to optimize a complete unitary.

## Results: unchanged R26 benchmark and new challenges

The **unchanged frozen observable rubric** improves from 9.2625 to **9.315278/10**; the separate previously measured-memory sensitivity is 9.412500/10. No new hardware, hosted-CI, or memory credit was taken. These ratings are bounded to the existing rubric and are not estimates of universal competitiveness.

| Panel (CX and depth objectives separately) | R26 CX | R28 CX | External CX | R26 depth | R28 depth | External depth |
|---|---:|---:|---:|---:|---:|---:|
| Frozen 22 full-unitaries | 1312 | **1269** | 1369 | 1786 | **1656** | 1998 |
| R26's 10 independent programs | 583 | **561** | 602 | 797 | **739** | 846 |
| Eight additional fixed-seed adversarial families | 410 | **400** | 480 | 492 | **447** | 623 |

Across all 40 programs R28 improved the primary CX objective in 20 and the primary depth objective in 30, tying the remaining cases. No measured primary regressions versus the retained incumbent. Versus the best measured conventional routes, CX 24 wins/16 ties, depth 34 wins/6 ties, zero losses. The fresh panel includes dirty-wire stars, phase cubes, affine interleaving, parity lattices, random Clifford+T, an ansatz, QAOA and dense noncommuting circuits. Strong conventional comparison includes Qiskit 2.6.3 level-3 recompilation of original and exact native primitive spellings; independently checked PyZX 0.10.9 included for the fresh Clifford+T case (38 CX/72 depth; strongest Qiskit 30/46; R28 26/27). Different objective winners can be different circuits. The broad results are selected measured portfolios, with the original/previous candidates retained; not a proof of minimum size, and not a claim that one static proxy selects every winner.

All 32 archived R26 small/fresh primary metric values repeated exactly. The new evaluation recorded 3,706 total route receipts and 9,319 numerical input replay receipts (including repeated spellings and controls), maximum admitted aligned state error 3.95e-14. Two emitted variants in the fresh dense noncommuting case were **refused** when external Qiskit transpilation exceeded the 1e-7 tolerance (8.8145e-7). The raw circuit agreed to 1.74e-15, including the independent older gate emitter; the failing compiled variants are not credited. This is a practical reason to verify external emitted circuits rather than trust a symbolic frontend alone.

### Observable compiler, same 144 single readouts / 24 joint programs

| Metric | R26 | R28 |
|---|---:|---:|
| Single CX wins / ties / losses | 127 / 17 / 0 | **129 / 15 / 0** |
| Single depth wins / ties / losses | 119 / 25 / 0 | **135 / 9 / 0** |
| Joint CX wins | 24/24 | **24/24** |
| Joint CX objective aggregate CX | 3083 | **3046** |
| Joint CX objective aggregate maximum depth | 2118 | **1961** |
| Joint CX objective aggregate depth sum | 4824 | **4590** |
| Measurement settings | 72 | 72 |

235 new verified observable routes and 1,477 independently checked product expectations, maximum discrepancy 8.00e-12 (wide independent MPS). The six 64-wire spin-dynamics depth ties all became wins: aggregate depth 620 -> 477; each readout had two independently checked candidates. One CX objective also improved 294 -> 264 (already a CX win). GHZ and 64-wire joint groups retain the prior results. Wide full-unitary results below are separately verified; no double counting.

## Wide full-unitary validation

This addresses the previous complete-unitary width gap on structured circuits, without asserting arbitrary 64- or 128-qubit dense-state simulation.

| Circuit | Strong previous or external control | R28 | Independent validation |
|---|---:|---:|---|
| 64-wire dirty fanout/fanin (each depth) | 63 | **12** | exact Qiskit Clifford equality, all signed generators |
| 128-wire dirty fanout/fanin (each depth) | 127 | **14** | exact Qiskit Clifford equality, all signed generators |
| 64-wire factorized phase cube | 168 CX / 13 depth | **126 CX / 10 depth** | exact affine signature plus 322 independent basis/phase checks per arm |
| 128-wire factorized phase cube | 336 CX / 13 depth | **252 CX / 10 depth** | exact affine signature plus 386 independent basis/phase checks per arm |
| 64-wire spin dynamics, CX objective | 497 CX (bounded R26) | **473 CX** | two independent MPS echoes, each >0.99999999999994 |
| 64-wire spin dynamics, depth objective | 322 depth (bounded R26) | **138 depth**, 499 CX | two independent MPS echoes, each >0.99999999999992 |

The 64-wire spin case verifies a genuinely noncommuting circuit: depth is 57.14% lower than the strongest tested previous depth arm; the independently selected CX arm is 4.83% lower than the strongest tested prior count arm. Both use the same all-to-all logical gate basis and arbitrary random product inputs for echo replay. The 64-wire prior controls are actual R26 / R25 / R23 candidates at windows 8/16/32 plus the original; control optima verified by independent MPS echoes. There is no previously admitted R26 complete 64-wire comparator in the archived small panel. Wide 64/128 stars trade more CX for depth: 63 -> 122, 127 -> 250. Qiskit full, greedy and layered independent Clifford synthesis each retained star depth 63/127 for these fixtures. No added wires or clean-target assumption. Earlier R23 diagonal walk matches cube CX count (126/252), depth 12 rather than 10. Thus factorization is not claimed to invent a new optimal count for these cubes.

## Mathematical mechanisms

1. **Affine phase normal form.** For monomial Clifford and diagonal Pauli rotations, the exact projective map is `|x> -> exp(i Σ_m θ_m parity(m & x)) |A x + b>`. `A` is an invertible binary map, `b` an affine offset, and all angles are represented as exact rational plus rational multiples of pi. Track the sign when moving an X through a phase. A phase-network route moves among invertible binary row bases using CX (row XOR). It applies a phase whenever the required parity appears, then synthesizes the final linear chart directly instead of restoring the identity and replaying the old linear program. Exact replay of the output affine map, offset, and phase dictionary is required.
2. **Bounded exact search.** Breadth-first search on `(current invertible chart, covered required parities)` yields a shortest CX path when it reaches the goal without exhausting the cap. This is an optimum only within the restricted CX/parity-rotation grammar. For 3 wires and all seven nonzero parities, the exact answer is six CX; independent enumeration of every path of length 0 through 5 (9,331 paths) finds no solution. Larger networks use forward/backward heuristics and retain the original. Disconnected support components are optimized as tensor factors, not declared globally optimal when borrowed wires are possible.
3. **Commutation frontier.** Pairwise exact Pauli commutation, signed Pauli transport and small local signed Clifford tableaux define a partial order: every unproved/noncommuting pair retains its original order. Bounded topological orderings expose affine phase regions and parallel stars. Every ordering edge is checked. Commuting *up to global phase* is sufficient for complete standalone circuits; do not treat these as phase-sensitive controlled-subroutine replacements without separately tracking the scalar phase.
4. **Dirty-wire parallel affine stars.** Conjugation by disjoint target-to-target CX pairs reduces the control fanout problem recursively. Unknown target values cancel, hence this is valid on arbitrary inputs. Fan-in is obtained by reversing/transposing the gate list. Every replacement has identical signed Clifford tableaux. Choose separately for depth because of higher CX count.
5. **Experimental multi-axis geometry.** Transport Clifford windows and jointly diagonalize commuting Pauli runs by signed symplectic elimination. Apply the phase-network optimizer within the entire run, optionally retain the resulting frame across later rotations, then reconcile the exact terminal Clifford. This yielded extra improvements (frozen depth 1662 -> 1656; fresh CX 404 -> 400, depth 455 -> 447) but is not a universal win. It remains optional, with unsuccessful routes retained in evidence.

### Entry point

```python
from axiom_gtc import full_unitary_r28_candidates
routes = full_unitary_r28_candidates(n, primitives, include_geometry=True)
# For a 64-wire program use explicit bounded incumbent search if warranted:
routes = full_unitary_r28_candidates(64, primitives, include_wide_r26=True,
    refine_routes=('reconciled_8_cx', 'rolling_full_32_cx'))
```

Return the candidate portfolio, preserve `original`, and independently select against the target basis and topology. For >=25 wires, default to the structured routes; explicit old wide search is capped at 64; new multi-axis geometry capped at 24. General affine signature capped at 256 wires, search on connected components capped at 24 wires/256 phase terms; optional bounded BFS cap <=500,000 states and <=4 active wires. Frontier window <=256 gates, public program cap 4096. All supported transformations are projective and native rows require canonical signed angle convention. No user/model/production routing changed.

## Noise and honest limitations

Seven fresh 4–6 wire complete circuits, independently evaluated with density matrices and arbitrary coherent input; route choice used only ideal resource counts, never noise outcomes. Under gate-local uniform noise p=.005, mean fidelity for depth-selected routes increases 0.80704 -> 0.80965. Under heterogeneous gate-local noise, 0.82439 -> 0.82819. However heterogeneous count-selected mean fidelity decreases 0.84383 -> 0.84148; the lower gate count does not guarantee lower error. The simple unit-tick idle model improves count-selected mean 0.71606 -> 0.72952 and depth-selected mean 0.73235 -> 0.74115, with one individual depth-route loss. Idle time modeled as discrete ASAP gate layers (not real hardware durations); no real noise measurements, no physical fault tolerance or hardware claim. Negative outcomes preserved in `noise.json.gz`. Routing-aware noise evaluation, arbitrary high-entanglement wide states and complete real-hardware QEC continue as frontiers. R27 adaptive QEC remains separate.

## Reproduction

`benchmarks/affine_frontier_r28/` contains compressed receipt files and machine-generated summary. Run scripts `benchmark_affine_frontier_r28.py`, `benchmark_commuting_geometry_r28.py`, `benchmark_observable_frontier_r28.py`, `benchmark_wide_affine_r28.py`, `benchmark_wide_observable_r28.py`, `benchmark_wide_r26_controls_r28.py`, and `benchmark_affine_noise_r28.py` with recorded panel selectors/seeds. `summarize_affine_frontier_r28.py` reconstructs the unchanged score and all aggregated results. Local regression 76 passed / 11 subtests; 12 focused R28 tests passed separately after public API refinement. Numerical verification uses Qiskit 2.6.3, Aer 0.18.4, NumPy 2.5.5, PyZX 0.10.9. Hosted GitHub CI remains blocked by previously confirmed account billing lock, not credited as passing. No claim of independent AI review; external numerical/Clifford verifiers and PyZX are independent software controls.
