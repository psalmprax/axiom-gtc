# AXIOM R26 — Exact terminal Clifford reconciliation

## Implementation result

R25 is preserved. R26 improves the *complete unitary*, not merely selected observables. The unchanged frozen observable rating moves from 9.2541667 to **9.2625/10**; the separate previously measured-memory sensitivity rating is 9.3597222/10. Full-unitary and noise outcomes are reported separately because the original breadth component was already fully credited. No rating inflation or hardware claim.

### Complete unitary: frozen 22-program panel

| Metric | R25 | R26 | Stronger conventional |
|---|---:|---:|---:|
| Aggregate CNOT count (CX objective) | 1361 | 1312 | 1369 |
| Aggregate circuit depth (depth objective) | 2034 | 1786 | 1998 |
| CX wins/ties/losses vs conventional | 2/20/0 | 11/11/0 | — |
| Depth wins/ties/losses vs conventional | 3/9/10 | 16/6/0 | — |

The R26 aggregate depth is 12.19% lower than R25 and 10.61% lower than the stronger native conventional control. Aggregate CNOT is 3.60% lower than R25. No regression against R25 on either primary objective, and no loss against the stronger conventional controls on this bounded panel. Different objectives may select different exact circuits.

### Independent ten-program full-unitary panel

Predetermined new seeds, ten families, arbitrary coherent input and zero input. All arms disable Qiskit's clean-ancilla assumption.

| Metric | R25-like | R26 | Stronger conventional |
|---|---:|---:|---:|
| Aggregate CNOT | 598 | 583 | 602 |
| Aggregate depth | 857 | 797 | 846 |
| CNOT W/T/L vs strong conventional | — | 5/5/0 | — |
| Depth W/T/L vs strong conventional | — | 6/4/0 | — |

These are panel-specific results, not proof of universal superiority.

## Mathematical method

For a window, compile the original unitary as a product of Pauli rotations followed by its exact Clifford product C. R25's rolling chart emits an equivalent state in coordinate frame F. The complete unitary is restored by a single terminal Clifford equal to C F†, rather than independently expanding the entire inverse chart F† and original C.

A Clifford is determined up to a global scalar phase by its signed action on every X_i and Z_i generator. The new implementation constructs that tableau exactly in binary symplectic arithmetic, validates its symplectic relations, eliminates pairs of conjugate generators, corrects the residual signs, and reconstructs the terminal operation. Every correction is independently checked against all signed generator images. Multiple deterministic pivot orders and local resource objectives are bounded alternatives. Original segments remain a valid opt-in fallback. No claim of global minimum-CNOT synthesis is made.

Native spelling handles single Pauli rotations and uniform XX/YY/ZZ rotations directly; more general rotations use signed parity charts. It also recovers a controlled phase from three exact consecutive commuting gadgets: RZ(θ/2) on each participating qubit and RZZ(-θ/2). Up to a global phase, their product is CP(θ). The equality is tested in exact PhaseAngle arithmetic, not by a floating threshold. This restores the QFT compiler's last frozen full-unitary depth loss to a tie; it is a native representation recovery, not proof of a new QFT algorithm.

The optional Qiskit external Clifford synthesis experiment is kept separate. It reached aggregate CX 1311, one fewer than the new native portfolio, but aggregate depth 1841 versus 1786 and four raw depth losses. It is not promoted into the default result.

## Observable compiler

Re-emission of the selected R25 routes improves raw depth wins 116→119, ties 28→25; no new losses. CX stays 127 wins/17 ties. All 24 joint CX cases still win. The stronger native-only operator cone is a separate verified control on 132 small-panel readouts: 117 CX wins/15 ties and 113 depth wins/19 ties. The two 64-wire cases preserve R25 results without new wide compilation.

## Fresh modeled noise

Six independent small circuits, uniform depolarizing and heterogeneous gate-local noise, exact density-matrix execution. The heterogeneous profile varies CX depolarization by ordered wire pair and single-wire amplitude damping; virtual RZ is noiseless. Circuit selection used ideal resource counts, not noisy outcomes.

| Channel | Mean R25-like fidelity | Mean R26 fidelity |
|---|---:|---:|
| Uniform, p=0.001 | 0.958426 | 0.960635 |
| Uniform, p=0.005 | 0.814802 | 0.822585 |
| Heterogeneous, p=0.001 | 0.965533 | 0.966633 |
| Heterogeneous, p=0.005 | 0.843185 | 0.847067 |

At p=0.005 the uniform comparison is 2 wins/4 ties; heterogeneous is 1 win/4 ties/1 loss. The negative heterogeneous case is retained. These are modeled physical-gate errors; idle, measurement, hardware calibration, fault-tolerant logical operations and QEC improvements are not established.

## Verification

- 94 local tests passed, one optional torch skipped, eleven subtests passed. New tests include signed tableaux at up to 12 wires, full matrix equivalence of random 2–4 wire windows, all Pauli axes up to three wires and exact controlled-phase identities.
- Frozen and fresh full-unitary panels total 1609 route receipts and 3218 numerical input-check receipts; the maximum aligned state discrepancy was 4.78e-14. Route receipt counts include alternative spellings and cached identical circuits; they are not counts of distinct mathematical proofs. The corresponding selected-window signed-generator receipts total 66504; each correction is checked exactly, counts include reuse across alternative spellings.
- Observable: 1281 new route/control receipts, 5703 numerical product checks, max discrepancy 3.64e-14.
- R25 QEC, fixed-coefficient limits and wide-circuit results remain unchanged. No additional hardware or hosted-CI credit.

Reproduce with benchmark_reconciled_full_r26.py (native and external flags; fresh holdout flag), benchmark_native_observable_r26.py, benchmark_reconciled_noise_r26.py. The summarized score is reproducible with scripts/summarize_r26.py from benchmarks/reconciled_frame_r26/validation.json.gz and the frozen prior summaries.
