# AXIOM R23 — certified adaptive state, partial frames, small Pauli algebras

## Assessment

**8.5125/10 (8.5/10)** under the unchanged R22 implementation rubric,
up from 7.0722/10. The target 9/10 is not yet demonstrated. R23 fixes
the previous dense-circuit certificate failure at a modest larger
coefficient budget, improves the frozen strong-comparator gate results,
adds bounded full-unitary and dynamic-circuit support, and produces
a small matched encoded-circuit noise gain. R18 QEC is unchanged.

## 1. Certified affine state representation

After moving Cliffords into the exact final frame, a computational-basis
input b and ordered Pauli rotations live on affine support b + span(X)
over GF(2). Echelon elimination computes independent translation
generators and represents both X and Z in that local coordinate chart.
The sign from the physical canonical Hermitian Pauli convention and
basis offset is explicitly retained.

A dense chart materializes 2^rank coefficients only when this fits its
declared cap. Otherwise a sparse chart may retain a bounded set of basis
amplitudes and discard small contributions with a certified l2-norm
error. The actual ideal evolution is unitary; the global state-error
ledger adds local trigonometric coefficient errors (R21 rational Taylor
enclosures), a conservative IEEE-754 binary64 product/addition error
bound, and discarded approximate-state norm. The expectation bound is
2e + e² plus explicit numeric dot-product error for a normalized ideal
state and state norm error e. Over-budget or inaccurate states refuse
certification rather than return falsely precise numbers.

144 tests against independent 75-decimal-digit forward state evolution
(72 dense, 72 bounded sparse) enclosed the reference; 62 sparse attempts
safely refused. All 72 dense requests admitted, maximum dense interval
diameter 3.82e-14 and error 6.92e-16.

### Frozen R22 resource panel

| Certification budget | R22 observable-only | R23 affine-or-observable |
|---|---:|---:|
| 512 retained coefficients/terms | 113/144 | 137/144 |
| Dense noncommuting, 512 | 0/18 | 12/18 |
| Hard dense/ansatz family, 512 | 11/36 | 29/36 |
| 4,096 reserve, all programs | not the frozen budget | 144/144 |
| Dense noncommuting, 4,096 reserve | not the frozen budget | 18/18 |

Use the same 512 cap for the rating: the larger reserve is valuable
but is not counted as fixed-budget success. On one difficult 12-wire
dense-noncommuting probe, Python-traced peak allocation for the failed
512-term Heisenberg route was 592,508 bytes; successful 4,096-amplitude
affine route used 411,488 bytes (30.55% less traced peak allocation).
The respective measured traced executions were about 1.305 s and
0.309 s. The traced-memory measure is not general RAM/RSS, and the
coefficient types differ. This is a separate memory-accounting result,
not grounds to pretend the 512 coefficient cap was met.

The exact finite affine chart still grows exponentially with general
translation rank. Arbitrary dense 64-qubit full-state simulation is not
claimed. The 64-wire structured cases retain R21's complementary
Heisenberg certificates.

## 2. Partial Clifford frames and shared symplectic blocks

For U = suffix * prefix, slice the suffix for all requested readouts.
Every possible Pauli word in its backward expansion is in the span
of transported requested labels and active rotation axes. Preserve the
pullback of an independent basis of that span through the prefix,
using the conventional exact local operator cone. Since conjugation
preserves products, every reachable word is preserved. The actual
prefix and sliced suffix are then emitted. This preserves the requested
operators for all input states, not the entire unitary.

Compare three fixed intermediate source quartiles plus the prior
full-frame slice. A bounded small-subspace optimizer additionally
localizes contiguous Pauli rotations:

- span rank <=4 by exact binary symplectic elimination;
- anticommuting pair -> X and Z on one effective qubit;
- commuting radical -> Z on additional pivots;
- exact Clifford chart is emitted once, local rotations share the
  chart, then the chart is explicitly uncomputed;
- low-cost pair search checks generated span combinations, not just
  displayed generators (e.g. wide logical X and Y reveal a short
  logical Z product);
- diagonal commuting parity walk shares CNOT differences between
  successive parities and restores each pivot;
- bounded DP chooses lower explicit CX/gate-count proxy blocks;
  actual external Qiskit costs and objective-aware selection follow.

Every transformed axis sign is Clifford-verified; rank and active
qubit count are checked. Small full-matrix tests verify original and
localized unitaries, including genuinely noncommuting blocks.

## 3. Frozen strong conventional comparison

Same 24 programs, 10 static families, 144 requested single readouts,
two extra line-routing programs, same Qiskit 2.6.3 O3 basis and seeds
as R22. Conventional compiled baselines are frozen, including the
wire and exact local operator cones. The R23 candidate includes new
partial- and compacted-block routes; it does not count a completely
unchanged conventional fallback as an independent strict win.

| Raw single-observable metric | R21 | R23 |
|---|---|---|
| CX wins/ties/losses | 27/53/64 | **62/53/29** |
| Depth wins/ties/losses | 38/42/64 | **83/43/18** |

1,287 new candidate route/group receipts, 4,635 independently verified
product expectations, max numerical difference 9.26e-12.
663 candidate routes contained actual localized blocks; 77 chosen
single-readout CX candidates were block routes. Some arithmetic,
Grover and dense random cases still lose. The search compares more
candidates, so compile-time overhead is real; no universal speedup.

At matched complete-program measurement settings:

| Objective | Strong conventional | R22 | R23 | R23 wins/ties/losses |
|---|---:|---:|---:|---|
| CX across 24 complete programs | 3746 | 3630 | **3529** | 14/10/0 |
| Sum of per-program maximum depths | 2296 | 2214 | **2123** | 15/9/0 |
| Measurement settings | 72 | 72 | 72 | unchanged |

Strict-Pareto no-regression alternatives are also recorded. The
CX-objective strict Pareto path produces 3576 CX at 72 settings,
and the depth-objective strict Pareto path gives aggregate max-depth
2144 at 72 settings. Relative to R22, matched CX wins 8 programs
and ties 16; depth wins 9 and ties 15. Portfolio ties are fallback,
not proof of novel superiority. The two line-routed program-level
results remain tied against the strongest comparator.

## 4. Explicit full-unitary and dynamic domains

**Full unitary**: materialize every transported Clifford at the end of
each chosen window (unlike observable slicing), and compact the
intervening Pauli rotations. Verify against the original native
Qiskit circuit under two coherent inputs including arbitrary complex
input, up to global phase with all reported permutations accounted.
22 static programs at bounded width, 308 route/input checks,
max L2 difference 3.94e-14. Raw full-unitary CX comparison:
2 wins, 20 ties; depth: 1 win, 9 ties, 12 losses. The two 64-wire
programs are not dense full-state verified. This is actual bounded
full-unitary compilation, not a universal advantage.

**Dynamic circuit**: bounded unnormalized branch vectors represent
computational measurements, resets, single- and multi-bit classical
conditional unitaries. Measurement/reset split histories without
coherently merging different records. In the direct sum of branch
amplitudes these channels have isometric dilations, enabling the
same norm-error ledger. An exact backward channel cone tracks both
quantum support and live classical bits, including the removal of
prior influence at an unconditional reset. It preserves requested
observable/classical moments, not every output of arbitrary dynamic
programs.

Ten dynamic benchmark cases, 120 raw/optimized observable moments
verified against independent density-channel propagation. Tests
include three teleportations, four ideal known repetition-code
correction cases (no error or one deterministic X), and three
random dynamic channels. 18 of 169 source instructions removed.
Explicit branch-budget refusal tested. Mid-circuit WHILE/complex
control, arbitrary Kraus channels, and real hardware remain outside
the supported bounded language.

## 5. Separate encoded-circuit noise comparison

Use the known three-bit repetition code, not a new QEC code.
A block of 12 continuous noncommuting logical X/Y/Z rotations is
compiled against conventional Qiskit O3, preserving the complete
physical unitary up to phase.

| Matched logical block | Conventional | Initial wide chart | Refined chart |
|---|---:|---:|---:|
| Native CX | 6 | 10 | **4** |
| Logical depth | 19 | 27 | **10** |
| Total gates | 34 | 46 | **17** |

The initial chart was worse. Searching all generated span words
revealed the short logical Z pivot, which allowed the shared
logical spin chart to use two CX to localize and two to restore.

Exact numeric density-matrix propagation with actual noisy physical
native gates, bit-flip probabilities p per CX-participating wire
and p/10 per single gate (including RZ), classical measurement
readout bit flips p, actual two parity syndrome extractions,
noisy conditional X correction and noisy decoding. Four independent
logical input states:

| p | Strong conventional mean state fidelity | Refined R23 mean |
|---:|---:|---:|
| 0 | 1 | 1 |
| .0001 | .998610755 | .999049635 |
| .001 | .986282960 | .990577465 |
| .005 | .935133734 | **.954635909** |

All 12 nonzero-rate/input-state comparisons favor R23. The initial
wide chart performed worse; its negative evidence is retained.
This is a demonstrated matched **simulated encoded-circuit-noise**
gain for this small biased channel and known code. It is not a
general depolarizing/correlated-noise threshold, not a new R18 QEC
code, not physical hardware, and not a universal logical-gate FT
certificate.

## 6. Same-rubric score

| Category | Maximum | R22 | R23 |
|---|---:|---:|---:|
| Independently checked correctness | 2 | 2.000 | 2.000 |
| Raw CX/depth efficiency | 2 | .774 | 1.318 |
| Broad supported task categories | 1.5 | 1.250 | 1.500 |
| Joint readout | 1 | .646 | .792 |
| Scalability at fixed 512 cap | 1 | .653 | .903 |
| Certified robustness | 1 | 1.000 | 1.000 |
| Reproducibility and hosted CI | .75 | .500 | .500 |
| Routing and physical validation | .75 | .250 | .500 |
| **Total** | **10** | **7.072** | **8.513** |

The broader capability score now includes the independently checked
bounded dynamic and full-unitary categories formerly unsupported;
it is not a claim of arbitrary-state generality. Encoded simulated
noise earns the corresponding .25 component; the real hardware
component is still zero. Hosted CI has not been credited.
The fixed-budget dense performance and 29 raw CX/18 raw depth losses
prevent an honest 9/10 rating. The larger-budget 144/144 result is
reported independently instead of moving the scoring goalpost.

## 7. Verification and reproduction

New opt-in modules: `certified_affine_state.py`,
`segmented_observable_compiler.py`, `pauli_subspace_compiler.py`,
`certified_dynamic_circuit.py`, `full_unitary_portfolio.py`.
The original R22/R21/R20 defaults are unchanged. Frozen R18 QEC remains
intact. Benchmarks use the R21/R22 optional pinned dependencies.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*_r23.py' -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_segmented_affine_r23.py --out segmented.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_full_unitary_r23.py --out full-unitary.json
PYTHONPATH=src python scripts/audit_certified_dynamic_affine_r23.py --out dynamic.json
PYTHONPATH=src python scripts/audit_encoded_noise_r23.py --out encoded-noise.json
python scripts/summarize_r23.py benchmarks/segmented_affine_r23/validation.json.gz \
  --out summary.json --local-passed
```

The segmented panel ran in three index ranges plus the line/memory
range, then merged with full-unitary, high-precision/dynamic and
initial/final encoded noise evidence. The archived compressed JSON
contains each execution receipt and all losing candidate results.
The rating script recomputes the original R22 rubric. Local targeted
regression: 79 tests passed, one optional Torch skip, 11 subtests.
No hosted CI pass or physical hardware run is claimed.
