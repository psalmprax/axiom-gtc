# R35 proof-guided geometry pilot: frozen test protocol

Baseline review head 7070a189ab5498b42a3c9b4cbd1bfa924583c52a; no change to R33 frozen language or circuit scores.

Hypothesis: exact occupation-number symmetry with demand-driven refinement can avoid premature splitting of an exchangeable state space. Generalize to local dimension d; no claim of general quantum speedup or a novel mathematical theorem.

Before implementing, fix the workloads:
- 24 fresh small circuits (seeds 35000..35023), d in {2,3,4}, respectively n in {8,5,4}; 12 steps alternating randomly selected collective unitary, count-dependent phase, and subset collective unitary. Verify *all* complex amplitudes versus separate dense application, including normalization and interference, tolerance 1e-10.
- structured wider panels: two sets of 64 qubits and 18 qutrits, seeds 35064,35065,35018,35019; 12 collective steps, then two disjoint singleton splits, continued collective and subset phases. Compare dynamic refinement with exact static final-partition symmetric simulation; require same state within 1e-10, measure peak/total stage state entries, wall time median of 3 warm-independent runs (no cache across runs).
- adversarial controls: nonunitary input, invalid site labels, unsupported operator, explicit state-entry budget, nonfinite matrix/phase; reject instead of approximating; include symmetry-free small regime and a layout with early splits (no promised benefit).
- interference control: collective Fourier twice with zero intermediate phase, compare coherent probabilities against a dephased transition baseline. No quantum advantage inferred: exact classical simulation is the comparator.
- separately replay actual R33 feature/checkpoint evidence if checkout dependencies permit; representation engine does not improve the LLM without integration and fresh training. Do not rank it above R33 from these synthetic circuit tests.

Second-stage refinement (declared after first receipt exists): preserve the first result. Test a new sparse Lie-generator route against the original recurrence, both dynamic and static, on all 28 fixed workloads plus 12 fresh small seeds 35100..35111, with the same correctness threshold. Gate log reconstruction independently checked; sparse generator nonzero capacity enforced. Compare wall times on the unchanged four wide cases. Actual R33 checkpoint feature audit: use the first full validation block from each adaptive quantum checkpoint, no training or selection; count exact equality of local preparation matrices and resulting occupation dimension; validate all 23 genuine chosen Pauli readouts using the occupation engine and existing feature plan.
