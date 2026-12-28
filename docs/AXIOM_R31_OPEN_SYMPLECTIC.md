# R31: open noncommuting quantum algebra and bounded sliced certification

R31 is an opt-in observable compiler, not a new physical QEC code, full-unitary
compiler benchmark, or physical quantum computer. Keep R30's specialist
intrinsic-rank certificates and all preceding receipts immutable. The
independently checked best-per-objective portfolio becomes the incumbent.

## Mathematical construction

Let V be the binary symplectic span of the signed Pauli rotation axes, with
dimension d and restricted alternating form of rank 2s. Symplectic pair
elimination and elimination of d-2s radical vectors give a Clifford chart
on exactly d-s active wires. This is optimal for localizing the *entire span*:
an embedding into k wires needs room for s hyperbolic pairs plus d-2s
mutually commuting independent radical directions, hence k >= d-s.
The signed map is replayed for every axis. This is a localization bound,
not a gate-count lower bound. Selection of sparse basis words and chart
roots is heuristic, while rank and signs are exact.

A diagonal block is then synthesized as an open parity walk. If U denotes
the original block, synthesis emits F U instead of unnecessarily restoring
the frame F, and every remaining axis and final readout is conjugated by F.
For arbitrary input psi, <psi|U† O U|psi> is invariant under the jointly
transported frame. The program can also elect to close a frame. This
distinction is essential: a readout-only route is not automatically equivalent
as a full unitary. The output port carries exact signed readout masks.

## Unchanged frozen rating

This 9.3708/10 score is the internal, preregistered observable-compiler
rubric for the fixed test panel and budget. It is not a repository-wide
quality rating, an independent general-purpose compiler rating, or a
claim that all circuits benefit. External reviewers using broader criteria
can legitimately assign a different rating.

| Metric | R30 | R31 |
|---|---:|---:|
| Strict rating (same rubric) | 9.3403 | **9.3708** |
| Single CX wins / ties / losses vs conventional | 129 / 15 / 0 | **133 / 11 / 0** |
| Single CX aggregate | 5,431 | **5,033** |
| Single depth aggregate | 7,766 | **7,468** |
| Joint CX aggregate | 2,985 | **2,788** |
| Joint maximum-depth aggregate | 1,715 | **1,630** |
| Joint measurement settings | 72 | 72 |
| Hard-query admissions at fixed coefficient cap | 29/36 | **30/36** |

Compared directly with R30, 63/144 individual CX counts and 37/144 depths
improved; 15/24 joint CX plans and 7/24 joint depth plans improved. No
primary-metric regressions. Coherent arbitrary-input checks for applicable
small circuits and independent native readouts on all 24 frozen programs
(including both 64-qubit cases) checked 422 new route receipts, 1,818
product comparisons; maximum discrepancy 4.44e-11; zero frozen-route
refusals. Against the stronger terminal-trimmed conventional comparator,
the selected advanced-only routes show 115 CX wins/29 ties, 118 depth
wins/25 ties/one loss, and joint 21 CX wins/3 ties, 23 depth wins/one tie.
Use the external fallback where it wins. Do not equate no R30 regression
with universal dominance. Six of the residual conventional CX ties
already have zero CNOTs.

## Sparse native-circuit tensor contraction

A second exact route builds the bra/ket network from local gates.
Cotengra is an optional symbolic planner; the evaluator contracts one
binary-index slice at a time and uses a separate elementwise
complex error-radius ledger based on directed binary64 bounds, certified
trigonometric intervals and conservative accumulation error. The cap is
a logical live coefficient-slot model, not process RSS or a physical
memory requirement; symbolic metadata and numerical-library memory
are not claimed to fit 512 bytes. The formerly refused hardware-ansatz
12-qubit query admitted at 480 slots, 256 slices, estimated 2,265,088
contraction FLOPs, interval width 1.83e-11, containing the separate
Qiskit reference. The other six dense noncommuting queries still refuse
at a 10-million estimated FLOP budget; sampled slicing paths require
astronomical work. A refusal is not an impossibility theorem. Planner
exceptions fail closed; no score assigned for a refused query.

## Reproduction and limits

Run the scripts under `scripts/benchmark_open_readout_r31.py` (targeted
and `--all-groups`, 24 cases), `benchmark_sliced_cap_r31.py`, and
`summarize_open_symplectic_r31.py`. Receipt data and regression logs
are in `benchmarks/open_symplectic_r31/`. Optional dependency:
`pip install -e '.[certified-network]'`; Qiskit/Aer are separate
benchmark dependencies. Local environment used Qiskit 2.6.3, Aer 0.18.4,
NumPy 2.5.5 and Cotengra 0.8.4. The open chart tests include independent
full matrices and signed arbitrary-input operator comparisons, a
128-wire chart, rounds of random small circuits, and refusal controls.

No new hosted-CI, hardware, realistic noisy fault tolerance, arbitrary
dense 64-qubit state, unrestricted universality, or quantum LLM credit.
The next major bottleneck is the dense noncommuting fixed-cap problem:
new representations must beat the existing time-space tradeoff, not
merely increase the cap or alter the rubric.

### Fresh adversarial replay

Six different fixed-seed families (two new observables each) were compared
with a limited R30 intrinsic-affine route portfolio plus independent direct
Qiskit routes, not the entire R30 frozen benchmark portfolio. R31 won 9/12
on both CNOT and depth, tied 3/12, no losses, 22 new verified receipts,
zero correctness refusals. The first run exposed a substantive external
translation assumption: Qiskit's default `qubits_initially_zero=True`
could select a clean-ancilla MCX decomposition inappropriate for an arbitrary
coherent input over all six wires. Corrected both the primitive translation and
native verifier to use `qubits_initially_zero=False` in the fresh harness;
both previously refused Grover queries then independently passed. Preserve
the original frozen-data protocol and its receipts; fresh results are separate
and are not used to increase the rating. The 70-test local regression passed.
