# AXIOM-IR R5 — continuum phase geometry (experimental)

## Hypothesis and scope

The continuous parameters of quantum theory do not give a finite register
infinite recoverable information. However, the physical state need not be
represented by an array of all amplitudes. Preserve the generating geometry
instead. This implementation was derived independently from the following
finite character identities, with no external paper or dataset imported.

For linearly independent binary generators \(G\) and offset \(b\), represent
an equal-magnitude affine state by

\[
|\psi\rangle=2^{-k/2}\sum_{u\in\mathbb F_2^k}
\exp\left(i\sum_j\theta_j(-1)^{m_j\cdot(b+Gu)}\right)|b+Gu\rangle .
\]

The real angles are continuous parameters. X, CX and SWAP transform the
affine basis and dual phase characters exactly; a parity rotation
\(e^{i\theta Z^m}\) adds a character. A phase with zero projected mask is
global and does not affect the measured quantities. No arbitrary internal H,
RX/RY, arbitrary amplitude distribution or generic noise process is admitted.

## Observable compiler

For \(P=i^{|x\wedge z|}X^xZ^z\), the expectation is identically zero if
\(x\notin\mathrm{im}(G)\). Otherwise define \(a=G^Tz\), \(v_j=G^Tm_j\),
and \(\alpha_j=2\theta_j(-1)^{m_j\cdot b}\) for generators odd under x.
The normalized character sum is

\[
\langle P\rangle=i^{|x\wedge z|}(-1)^{z\cdot b}
\sum_{J:\bigoplus_{j\in J}v_j=a}
\prod_{j\in J}i\sin\alpha_j\prod_{j\notin J}\cos\alpha_j .
\]

This follows by multiplying \(e^{i\alpha\chi}=\cos\alpha+i\chi\sin\alpha\)
and summing characters; only the target character survives. Exact GF(2)
elimination supplies a particular subset and a kernel basis. Connected
components of the fundamental dependency circuits span independent
subspaces, so their coefficients multiply. For each component the compiler
chooses direct character assignments of size 2^rank or kernel assignments of
size 2^nullity, whichever is smaller. It rejects cases that exceed the
requested work budget rather than silently approximating them.

The first implementation hit a large connected residual on the real CSS
code with coherent rotations on all 64 physical sites. A second route
accepts an explicit internal coordinate subspace (12 logical coordinates
for this code). It builds a Walsh table only on that subspace and solves
outer-coordinate constraints before summing valid outer subsets. This is
not an arbitrary-code partition discovery algorithm. The internal table is
capped at 20 bits and the contraction has a preflight work bound. General
chart queries do not require NumPy; the partitioned route does.

For a single trainable phase angle, the expectation has frequencies
0 and +/-2, giving the analytic gradient

\[
\partial_{\theta_j} E=E(\theta_j+\pi/4)-E(\theta_j-\pi/4).
\]

Binary algebra and the identities are exact; trigonometric and complex
evaluation uses binary64, not infinite-precision amplitudes. Angles are
reduced modulo the projective period pi; a global phase is immaterial.

## Verification and admission

- Independent literal dense physical-state expectations for small random
  affine charts, exhaustive Pauli queries, and gate-by-gate X/CX/SWAP/phase
  sequences; numerical finite-difference gradient control.
- Fresh synthetic full-support charts at 8, 12, 16, 20, 64, 128 and 256
  qubits. Random CNOT conjugations and shuffled character masks hide the
  original local block labels; the compiler's input is a full-space basis
  and only the transformed masks. Independent original-block literal sums
  supply a structured reference, and full dense state arrays are actually
  run only through 20 qubits.
- Actual repository R6 rank-exchange 64-data/12-logical CSS code, uniform
  logical superposition with 24 logical parity phases. The chart describes
  a 32-dimensional affine support (2^32 physical basis words). First
  8 coherent physical Z rotations, then all 64; two independent seeds each.
  The independent controls use the existing CSS logical array engine and
  Heisenberg expansion (8 rotations) or a half-subset syndrome join with a
  Walsh transform of the explicit 4096-amplitude logical state (64
  rotations). Full-rotation observables are selected by physical X weight
  28–34 so the reference remains bounded. These are coherent unitary error
  models, not repeated noisy syndrome extraction or a QEC threshold test.
- A connected 64-qubit, 128-character hard control is refused under the
  standard work cap. This negative result is part of the benchmark.

The measured receipt is
[benchmark.json](evidence/axiom-ir-r5-phase-chart/benchmark.json). Timings are
cold chart creation + complete query batches, with medians of repeated runs
on one CPU host; the reference CSS logical state is prepared before timing.
The structured chart-size field is a hypothetical packed mask/angle payload
including basis masks and offset, not Python process RSS or a measured
checkpoint file. Dense complex128 size is computed, not allocated at large n.

### Recorded results

| Panel | Result |
|---|---:|
| Synthetic dense 16 qubits | 3.41x faster, 12 queries |
| Synthetic dense 20 qubits | 58.30x faster, 12 queries |
| Synthetic dense 8/12 qubits | 0.56x / 0.27x; dense wins |
| Hidden 64-qubit full support | 4,152-byte packed description; 0.033 s for 12 queries |
| Hidden 128-qubit full support | 13,032 bytes; 0.084 s for 12 queries |
| Hidden 256-qubit full support | 45,504 bytes; 0.233 s for 12 queries |
| Actual CSS, 8 coherent rotations (128 queries) | 1.38x / 1.97x faster on two seeds |
| Actual CSS, 64 coherent rotations (16 queries) | 4.05x / 6.34x faster on two seeds |
| Largest absolute error (all benchmark comparisons) | 1.17e-15, to independent references |
| Hard connected control | Refused; no approximation |

The 256-qubit full support is highly structured and is not an arbitrary
256-qubit register. The original-block oracle is also efficient at large
sizes, and the reported dense speedups are only for actually allocated
small dense controls. The 64-rotation CSS comparison uses an efficient
specialized baseline rather than a hypothetical 2^64 state array.

## What this does not establish

This is an opt-in experimental compiler, not a new physical quantum computer,
universal efficient classical simulation, proof of quantum advantage, new
QEC code, full-model LLM quality improvement, or an improvement to the
900-qubit DQI decoder. Dense execution remains faster for several small
cases. Arbitrary entangled states and hard connected phase contractions
retain exponential complexity. The existing trained hybrid model contains
RY/CX blocks and should not be automatically replaced by this phase-only
chart. A next experiment is a trainable chart-based readout layer, matched
for parameter count and compute against the existing hybrid and classical
models. Independent full circuit-noise fault-tolerance work remains open.

Existing defaults and all accepted baselines are unchanged.

Reproduce from repository root:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_geometric_phase_chart.py -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_geometric_phase_chart.py --out docs/evidence/axiom-ir-r5-phase-chart/benchmark.json
```
The scoped regression run passed 46/46 tests, including the previous R4 hybrid checkpoints. See local-tests.txt.
