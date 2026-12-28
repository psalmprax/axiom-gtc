# R30 independently measured general compiler rating

**R30: 9.3402777778/10 (9.34/10).** R29 scored the same on the unchanged frozen rubric. This is now a new R30 evaluation, not an inherited score: all 24 frozen programs, including all 144 single readouts and the constrained 72-setting joint plans, were replayed. R30 candidates were generated from exact signed incumbent primitive routes in every program, with bounded intrinsic affine synthesis and additional signed symplectic search for tied-CX readouts containing exact modular phase rotations. The incumbent is retained if a new route fails to improve resource objectives. Exact same native basis, external comparison settings, program seeds and rating weights as R29. The comparison is not a hardware validation or arbitrary-unitary optimality claim.

| Frozen metric vs conventional | R29 | R30 |
|---|---:|---:|
| Single CX wins / ties / losses | 129 / 15 / 0 | 129 / 15 / 0 |
| Single depth wins / ties / losses | 144 / 0 / 0 | 144 / 0 / 0 |
| Joint CX wins | 24/24 | 24/24 |
| Joint depth wins | 24/24 | 24/24 |
| Joint CX-optimized total CNOT | 2989 | **2985** |
| Joint depth-optimized depth sum | 4330 | **4329** |
| Settings | 72 | 72 |

Against R29 itself, R30 improves three single-readout depth cases (141 ties; no losses) and one joint CNOT case (23 ties; no losses). These improve raw metrics without changing frozen win/tie classifications. The old stronger terminal-trimmed conventional comparator still exposes two single depth losses in the advanced-only arm and three joint CX ties; the fallback remains available. Six of the 15 frozen CX ties already use zero CNOTs, which cannot be beaten by a lower CNOT count.

| Rubric component | R30 |
|---|---:|
| Correctness | 2.0000 |
| Single-observable efficiency | 1.9375 |
| Breadth | 1.5000 |
| Joint readout | 1.0000 |
| Scalability | 0.9028 |
| Certified robustness | 1.0000 |
| Reproducibility and CI | 0.5000 |
| Routing and physical validation | 0.5000 |
| **Total** | **9.3403/10** |

The fixed rubric weights and previously measured non-observable controls are retained; no additional hardware, hosted CI, memory or scalability credits are assigned merely for adding a specialized phase-rank solver.

Validation evidence: 273 source programs recompiled, 278 incumbent routes independently replayed (exact previously archived resource counts), 52 independently checked new R30 routes, 1,339 verified product receipts, maximum numerical discrepancy 9.25e-12, and zero correctness refusals. Both 64-wire programs included. Of the 273 sources, 192 have no exact modular phase component; R30's specialized phase algorithm is not expected to dominate these continuous-angle workloads. 98 passed tests were already recorded for the R30 implementation.

**Why the score is unchanged despite R30's substantial improvement:** its new exact intrinsic-rank T-count certification and wide structured phase synthesis are not metrics in the historical observable rubric. They are separately reported in [R30 intrinsic tensor rank](AXIOM_R30_INTRINSIC_TENSOR_RANK.md): 17/18 exact minima certified including the optional extended obstruction case, 256-wire structured case 784 -> 64 T-gates, and 96.3x faster exact certificate checker at 128 wires under the measured checker benchmark. Do not inflate the old rating by retrospectively changing its weights. R30 is the current compiler incumbent and the specialist benchmark winner on its verified domain, while the general score is equal. Hybrid quantum LLM integration and real hardware remain unverified.

Reproduce: `scripts/benchmark_observable_rating_r30.py` (24 cases; `--start` and `--limit` for subsets). The complete compressed evidence is `benchmarks/intrinsic_phase_rank_r30/observable-rating.json.gz`; `scripts/summarize_observable_rating_r30.py` reproduces the score. The current registry points to R30's independent replay instead of inherited R29 scores for the observable panel.
