# AXIOM R25 — Rolling Clifford frames

## Research result

**Strict frozen-panel score: 9.2541667/10**, up from R24 8.8388889, without changing the scoring weights, coefficient cap, or CI/hardware credit. The separate measured-memory sensitivity score is 9.3513889. Neither is a universal superiority or hardware-readiness rating.

| Frozen panel (24 circuits, 144 readouts) | R24 | R25 |
|---|---:|---:|
| Single CX wins / ties / losses | 86 / 56 / 2 | 127 / 17 / 0 |
| Single depth wins / ties / losses | 95 / 45 / 4 | 116 / 28 / 0 |
| Joint CX wins / ties / losses | 16 / 8 / 0 | 24 / 0 / 0 |
| Joint CX, 72 settings | 3392 | 3083 |
| Depth-optimized aggregate maximum depth | 2097 | 1835 |
| Depth-optimized sequential depth sum | 5382 | 4625 |

R25 uses 9.11% fewer joint CX than R24 and 14.88% fewer than the exact conventional catalog (3622 CX). Depth-optimized aggregate maximum depth drops 12.49% against R24 and 19.45% against exact conventional (2278). Its total gate count increases on the depth objective (12434 to 12635); report the trade-off rather than imply universal dominance. The strict Pareto option is also retained.

## Mathematical transformation

A signed Pauli rotation is (R_P(a)=\exp(-iaP/2)). For an accumulated Clifford frame (F), maintain the invariant that the emitted circuit state equals (F U |\psi\rangle), where (U) is the original processed rotation sequence. For each original next axis, transport its signed label to (F P F^\dagger).

Choose a local Clifford chart (C) such that (C F P F^\dagger C^\dagger=sZ_j), (s\in\{+1,-1\}). Emit C first, then RZ with angle sa (operator product RZ(sa) C), yielding (C F R_P(a) U|\psi\rangle). Either restore C immediately or retain the new chart (CF), transporting all remaining axis and measurement labels. At termination, measuring (F O F^\dagger) exactly preserves the original expectation and commuting products for arbitrary inputs. For full-state semantics, explicitly emit the inverse cumulative frame and all transported original Cliffords; global scalar phase is irrelevant. The code checks every pivot and signed conjugation. Tree/star choices and lookahead are bounded heuristics, not a global circuit optimality theorem.

The distinction from R24 is fundamental: its independent gadgets ordinarily uncompute a local parity chart after each rotation, whereas R25 may carry forward and amortize that coordinate change. Reversible frame restoration is preserved where full-unitary semantics require it.

## Fresh independent panel

Twelve predetermined unseen seeds, ten circuit families plus two nearest-neighbour line-routing cases. Fixed cuts and search policy; exact conventional commuting-subset partition; identical 36 measurement settings. The fresh benchmark is not used to compute the frozen score.

| Fresh panel | Wins | Ties | Losses |
|---|---:|---:|---:|
| Raw portfolio CX, 72 readouts | 58 | 10 | 4 |
| Raw portfolio depth, 72 readouts | 59 | 11 | 2 |
| Joint CX, 12 circuits | 11 | 1 | 0 |
| Joint depth, 12 circuits | 9 | 3 | 0 |

Aggregate joint CX falls 1607→1411 (12.20%), and depth-optimized aggregate max depth 1055→843 (20.09%). Raw fresh losses are retained, not hidden by conventional fallback; the joint route may retain the independently validated conventional fallback. The new rolling-only arm is separately reported in the JSON (including unavailable routes).

Negative control: the initial fresh Grover-6 baseline under Qiskit 2.6.3's default clean-ancilla assumption failed an arbitrary coherent-input probe (error 0.104633749). All twelve fresh cases were rerun with qubits_initially_zero=False in primitive and native compilation for all arms; independent oracle checks passed. This is a comparator configuration issue, not evidence that R25 wins it. The prior frozen-panel compiler policy remains unchanged for reproducibility. A supplemental 19 selected 12-wire rolling routes were independently checked on an unseen coherent input plus the original zero input.

## Validation and limitations

- 2592 new rolling route receipts and 14182 independent numerical product checks (frozen and fresh panels, not including the supplemental coherent audit). Maximum new discrepancy 3.54e-14.
- Full-unitary windows: 22 static programs, 176 new route receipts, max aligned error 3.95e-14. No additional primary CX wins versus R23; two depth wins versus R23. Raw conventional comparison still has ten depth losses. Retain the conventional fallback for full-unitary execution.
- 88 local tests passed, one optional torch skipped, eleven subtests passed. The test suite verifies all signed charts on four wires and complete matrix identities for randomized two-to-four-wire circuits, including restoration, plus budget refusals.
- The two 64-wire frozen cases retain R24's verified routes and are not newly compiled/validated in R25. Seven fixed-512-coefficient hard readouts remain unadmitted, although R24's larger-budget, lower-traced-memory path is retained.
- Real hardware, universal fault tolerance, QEC superiority, and arbitrary 64-qubit full state simulation are not demonstrated. R18 QEC and previous compiler benchmarks are unchanged. Hosted CI is not credited.

## Reproduction

`scripts/benchmark_rolling_frame_r25.py`: frozen R24 replay by case range and line panel. `scripts/benchmark_rolling_holdout_r25.py`: fresh predetermined panel. `scripts/benchmark_rolling_full_r25.py`: full-unitary windows. `scripts/audit_rolling_coherent_r25.py`: independent 12-wire coherent audit. `python scripts/summarize_r25.py` reproduces the score from `benchmarks/rolling_frame_r25/validation.json.gz`. The unmodified R24 evidence supplies the unchanged rating components.
