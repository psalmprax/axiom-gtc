# R38: Native coherent Pauli-flow and rolling separator geometry

Scope: expectation values of Pauli products on a computational-basis input,
including arbitrary finite-angle Pauli rotations and native Clifford gates.
This is classical, proof-guided simulation. It does not construct an arbitrary
full state or unitary, claim quantum hardware speedup, or establish universal
superiority. R37 remains the frozen baseline; R38-C is an explicit opt-in route.

## Derivation

Use noncanonical Pauli coordinates (X^x Z^z), with the canonical phase
(i^{|x\cap z|}) recorded separately. Clifford conjugation preserves affine
binary (x,z) coordinates: CNOT maps (x_b\gets x_b \oplus x_a),
(z_a\gets z_a \oplus z_b), while H exchanges the two bits and contributes
((-1)^{xz}). S, SDG, CZ, X/Y/Z and SWAP have analogous exact phase/affine
rules. No phase is dropped.

For an arbitrary rotation (U=\exp(-i\theta P/2)) with canonical Hermitian P,
if Q anticommutes with P,
[
 U^\dagger Q U = \cos(\theta)Q + i\sin(\theta)P Q.
]
If they commute, the result is Q. Introduce a binary choice h at each
potentially anticommuting rotation. The exact anti-commutation predicate is a
linear parity of the current Pauli coordinate bits. A branch factor has four
cases: commute/stay = 1, commute/branch = 0, anticommute/stay = cos(theta),
anticommute/branch = sin(theta) times the exact phase
(i^{1+|p_x\cap p_z|}(-1)^{p_z\cdot x}). The branch updates coordinates by
xor of the rotation mask. Final computational-basis evaluation requires
(x=0) and contributes the sign ((-1)^{z\cdot b}).

A native circuit therefore becomes a constrained factor graph over all
coherent Pauli histories. The graph can have a small separator even when the
global reachable-state rank, number of Pauli terms, or coherent bridge count
is too large for prior methods. R38-A solves terminal affine constraints and
constructs bounded parity factors; an independent rank and image verifier
checks the solution chart. Inconsistent constraints return exact zero only
after replaying an XOR contradiction witness. Every long parity is split into
reused exact XOR variables, preserving its unique feasible assignment. The
elimination-bucket verifier independently reconstructs all scopes and ensures
that each variable is summed exactly once.

R38-B removes constant phases, delays all numerical factor-table construction
until the structural chart is selected, and introduces rolling parity
materialization at native wire updates. Auxiliary parity labels are
deterministically constrained, not new free histories. Bitset planning plus a
restricted min-fill fallback enables additional exact routes.

R38-C avoids expensive global planning by trying rolling native charts first
when the global trace has more than 64 genuine branch choices. A fixed
250,000-work/width-12 early acceptance rule bounds planning overhead for
sufficiently cheap charts. Degree-only fallback retains explicit refusal. No
candidate selects a chart based on measured answer, external reference, or
observed numerical accuracy.

All legal histories, including negative and complex cross phases, are summed;
none are sampled or truncated. Binary64 center/radius arithmetic encloses
trigonometric inputs using the existing certified rational-angle bounds.
Complex multiplication uses explicit real/imaginary operations and a
conservative L1 error disk including product, sum and subnormal error terms.
Exact signed monomials are applied without extra rounding. A query whose
imaginary residual is not enclosed, arithmetic overflows, or final interval
is too wide is refused. Reported table capacities count logical factor
entries; the calculation additionally holds real, imaginary and error
arrays, parity metadata and scratch. They are **not** RSS measurements.

## Frozen and held-out comparisons

The first panel contains 12 randomly labeled, connected graphs ranging from
12 to 64 wires (6 trees, 4 ring/ladder, 2 densely connected controls). Each
uses multiple independently selected native Clifford and continuous
rotation layers, with 3 global and 3 local Pauli readouts. The candidate
receives only the native gate list, requested observables and basis state.

Independent Qiskit 2.6.3 / Aer 0.18.4 used 1 CPU thread, dense simulation
for widths <=20 and MPS without chosen bond truncation both in original
physical wire order and in a deterministic graph-DFS layout. Direct Aer
64-wire MPS rejected the target width. The independent opt_einsum 3.4.0
reference contracts native gate matrices on doubled ket/bra timelines (not
Pauli history); a separate stronger tree-only reference decomposes each
controlled gate as two direct local 2x2 matrix products and contracts
child-edge messages, with no affine chart, candidate phase factors or
reference to candidate answers. Both keep every tensor coefficient, with
bounded resource refusal. This independently covers all 18 tree circuits,
including three distinct 64-wire instances where direct Aer did not run.

All timings are CPU wall times including route-specific preparation/planning
and query execution, excluding Python import. Separate runs had shared-CPU
contention and are not deterministic throughput guarantees; strongest
available complete external comparator is selected retrospectively only for
comparison. Timeouts and refusals retained, not counted as speed wins.

| Panel | R37 full / queries | R38-A full / queries | R38-B full / queries | R38-C full / queries |
|---|---:|---:|---:|---:|
| Initial mixed 12 | 4/12, 42/72 | 5/12, 49/72 | 7/12, 51/72 | **7/12, 56/72** |
| First held-out 6 trees | 2/6, 24/36 | 4/6, 30/36 | 5/6, 30/36 | **6/6, 36/36** |
| Second fresh 6 trees | not run | not run | not run | **6/6, 36/36** |

C's 128 of 144 queried expectations across the 24 circuits are certified.
It has zero subprocess timeouts, including both earlier B timeouts on the
mixed panel. B admits all 6 on the 24-wire ring case where C admits only 5;
B's slower min-fill option remains available experimentally. The C route
is slower than frozen R37 on 3 of 4 jointly complete old mixed cases and
both jointly complete first holdout tree cases. Retain the prior R37 route
for workloads where it is cheaper; no default promotion.

| C comparison | Fully matched | Wins | Median comparator/C |
|---|---:|---:|---:|
| Initial mixed, fastest completed independent external | 7 | 6 | 1.80x |
| First holdout, fastest completed external | 6 | 5 | 1.20x |
| Second fresh, independent tree reference | 6 | 5 | 1.99x |

Across all 336 available candidate/reference pairs (including repeated
references for a single query), the worst discrepancy is 2.373e-10
(Aer MPS); all agreed within 1e-8 allowance for independent numerical
reference error. The candidate's own widest certified interval is
4.36e-14. The initial mixed panel has 186 crosschecks, first holdout 114,
second fresh 36. No amplitude truncation is used in the candidate.

### Three independent 64-wire circuits

| Seed | R38-C seconds | Tree reference seconds | Candidate largest separator | Reference largest intermediate | Candidate logical live entries | Max difference |
|---:|---:|---:|---:|---:|---:|---:|
| 38005 | 1.889 | 2.057 | 2,048 | 65,536 | 5,840 | 6.11e-15 |
| 38105 | 1.054 | 1.180 | 2,048 | 65,536 | 5,957 | 6.22e-15 |
| 38205 | 1.096 | 1.236 | 4,096 | 16,384 | 6,080 | 2.47e-16 |

The first 64-wire circuit has up to 229 genuine coherent branch choices,
with dense readouts retaining values near 1.45e-17, 1.53e-14 and -1.08e-15
and local expectations near 0.8044, 1.546e-5 and 0.0035783. The independent
tree tensor reference reproduces these without candidate phase logic.
The observed advantage is modest against this very strong tree-specific
reference (~1.09–1.13x), while logical separator sizes are much smaller.
This does not imply the same gain on generic 64-wire dense circuits.

## Limits

Five of twelve mixed-panel cases still fail full admission: two ring/ladder
and two densely connected controls plus the partially admitted 24-wire
ring/ladder. Wide nonlocal dense circuits can remain exponentially hard.
This is an observable algorithm, not a general full-state simulator; no
new QEC code, decoder-width reduction, quantum LLM advantage, or hardware
claim is made from this track.

## Reproduction

Production dependencies unchanged (NumPy). Qiskit/Aer and opt_einsum are
benchmark-only. Entry point:
```python
from axiom_gtc.r38_pauli_flow_refined import observables_flow
result = observables_flow(n, gates, [(x_mask, z_mask)], basis=0,
    max_table_entries=65536, max_live_entries=524288,
    max_work=12000000, tolerance=1e-8)
```
The query batch is limited to 64 and resource limits apply per query.

- [Preregistration and refinement chronology](../benchmarks/r38_pauli_flow_protocol.md)
- [Initial A/R37/Aer receipts](../benchmarks/r38_pauli_flow_receipt.json)
- [Refinement B receipts](../benchmarks/r38_pauli_flow_refined_receipt.json)
- [Initial C receipts](../benchmarks/r38_pauli_flow_portfolio_receipt.json)
- [First holdout A/B/R37/Aer](../benchmarks/r38_pauli_flow_holdout_receipt.json)
- [First holdout C](../benchmarks/r38_pauli_flow_portfolio_holdout_receipt.json)
- [Fresh C](../benchmarks/r38_pauli_flow_portfolio_fresh_receipt.json)
- [Independent general gate-tensor](../benchmarks/r38_gate_tensor_reference_receipt.json)
- [Independent tree-tensor](../benchmarks/r38_tree_tensor_reference_receipt.json)
- [Reconciled summary](../benchmarks/r38_pauli_flow_summary.json)

```sh
PYTHONPATH=src python scripts/benchmark_r38_pauli_flow.py --out /tmp/flow-mixed.json
PYTHONPATH=src python scripts/benchmark_r38_pauli_flow.py --holdout --out /tmp/flow-holdout.json
PYTHONPATH=src python scripts/benchmark_r38_pauli_flow.py --fresh --portfolio-only --out /tmp/flow-fresh.json
PYTHONPATH=src python scripts/benchmark_r38_gate_tensor_reference.py --out /tmp/gate-reference.json
PYTHONPATH=src python scripts/benchmark_r38_tree_tensor_reference.py --out /tmp/tree-reference.json
PYTHONPATH=src python scripts/verify_r38_flow_receipts.py
PYTHONPATH=src python -m pytest -q tests/test_r38_pauli_flow.py
```

Five focused tests passed: 288 independently evaluated dense expectation
comparisons over all three candidate engines and all supported native gate
families, nontrivial basis input, denominator-7 exact phase angle, rolling
coordinate/phase direct-dense replay, chart tamper, contradiction witness,
separator tamper, strict caps and typed batch controls. Full repository CI
and hardware runs are not claimed.
