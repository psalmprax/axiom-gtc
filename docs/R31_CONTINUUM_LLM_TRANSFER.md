# R31 transfer to the actual R6 hybrid quantum language model

**Decision: keep the optimized R6 analytic DAG on CPU.** R31 is useful as
a quantum-circuit compilation route for the same trained feature layer.
It does not improve the frozen model's prediction accuracy or establish
quantum hardware advantage. No model weights, training, production defaults,
or frozen compiler rating were changed.

## Matched parameterized circuits

The R6 model has 23 Pauli features and 16 trainable shared offsets. Its 8-wire
phase block has 16 generators; the 64-wire block has 144. The full wide
generator span has 64 independent Z axes and remains 64-dimensional; R31
does not claim to compress that whole span onto fewer physical wires.

All proper two-colorings of the noncommutation graph, up to exchange of the
two measurement settings, were enumerated (two at 8 wires, four at 64).
Each route removes phases commuting with all the readouts in its group.
The conventional and R31 arms both use the same two measurement settings,
plus-state preparation, readout chart and Qiskit 2.6.3 symbolic optimization
level 3 in `rz,sx,x,cx` with initially-zero assumptions disabled.
R31 tests two bounded beam configurations. The stronger conventional
control is minimized over the same colorings. Resource totals are logical,
unrouted all-to-all circuits, not measured physical error or latency.

| Register | Conventional CNOTs / max depth | R31 min-CX / max depth | R31 balanced CNOTs / max depth |
|---|---:|---:|---:|
| 8 | 32 / 19 | 26 / 21 | 27 / 18 |
| 64 | 168 / 22 | 114 / 26 | 134 / 22 |

The balanced 64-wire route cuts CNOTs by **20.24%** at unchanged maximum
depth; the minimum-CX route cuts CNOTs by **32.14%** but increases maximum
depth. Neither is a universal noise advantage. Balanced and minimum-CX
are separately selectable; the numerical runtime experiment tests the
minimum-CX route, not a combination of incompatible objectives.

## Verification on four stored trained checkpoints

Tag each shared continuous angle with an exact distinct rational,
replay every signed Pauli-axis image through the output Clifford chart,
and independently compare the entire tagged phase multiset and all
2n signed Clifford generators. Transform the resulting output-coordinate
polynomial into an analytic DAG. Because the retained Clifford frame
is an invertible linear bit map, the plus-state is invariant; the final
Z-phase representation is exact for the supported circuits.

Two 8-wire and two 64-wire trained R6 checkpoints (original dense source
and independent sparse-source seed) were replayed on the pinned original
held-out regression corpus. This is not a new independent language corpus.
All 23 features and the shared-angle VJP were checked on the actual first
384 hidden rows per checkpoint. For 8 wires, independently evaluate
the full 256-amplitude state and derivative; four real angle rows per
checkpoint additionally verify the emitted native circuit with Qiskit
statevectors. Deliberately invert a readout sign to test rejection.
At 64 wires no dense state-vector claim is made; use exact signed-coordinate
replay, the optimized DAG, existing independent trie and directional
finite differences of shared parameters.

- 81,296 held-out predictions preserved; zero argmax differences.
- Maximum complete-logit discrepancy 3.56e-15 under NumPy inference.
- Maximum feature discrepancy 4.45e-16; VJP discrepancy 2.45e-15.
- Independent 8-wire full-amplitude and VJP discrepancy below 8e-15;
  emitted circuit maximum error below 3e-15.
- Negative wrong-sign control differed by more than 1.99.
- Perplexity and next-character accuracy remain identical to the existing
  model at numerical precision.

## CPU performance and admission

The minimum-CX transported route uses two independently evaluated coordinate
DAGs; numerical operation sharing across groups is worse than the
established single DAG (71 and 153 multiplies at 8 and 64 wires respectively).
Measured order-interleaved native kernel forward/VJP and complete-model
NumPy inference on the same weights and batch sizes are archived. The R31
route did not consistently accelerate CPU inference; no replacement was
admitted. Preserve the existing single analytic DAG. A physical circuit
may still benefit from the reduced CNOT count profile, but such a claim
requires matched noisy/hardware tests; exact compilation cannot improve
ideal predictions on its own.

Reproduce with `scripts/benchmark_r31_continuum_transfer.py --out result.json`.
Uses the archived R6 weights, original corpus SHA verification, Qiskit,
NumPy, SciPy and the existing R6 native phase DAG library. Evidence:
`benchmarks/open_symplectic_r31/model-transfer.json.gz`; focused tests
`tests/test_r31_continuum_transfer.py` (2/2 passed). The benchmark is opt-in
and does not retrain the language model.
