# Causal-prefix separator for certified Pauli expectation

Base PR #9 3d123ed62a75e53e358602574d7d64391a2a3aab. This opt-in
route extends the exact moving-frame/interval method without replacing
R1 wire aliasing, R2 rank-two factors or R3 bounded recurrence.

The prefix interaction graph has a hyperedge for each retained Pauli
rotation's support. If the graph has disjoint components G_j, then
the exact prefix unitary and computational-basis input factor across
them. The prefix observable expectation is the product of the local
Pauli expectations, not an independence approximation. Choose the
longest prefix for which every component has at most three wires and
the explicit coefficient-cap accounting fits. Each component stores
its full 4^k Pauli scalar interval table, initialized by computational
basis eigenvalues. During each rotation, conjugate anticommuting
Paulis in disjoint pairs, updating both entries simultaneously with
the old entries and certified sin/cos. The exact sign of iPQ is
verified to be opposite for the reverse pair. The remaining suffix
uses the signed prefix quotient/DFS memoized recurrence of R3, with
terminal values given by the independent table products.

The memory ledger reserves 2*sum_j 4^|G_j| scalar table slots,
four trig and two saved interval endpoints per retained suffix
rotation, 32 arithmetic temporaries, two slots per memo entry.
No external coefficient spill. This is a logical live scalar count,
not process RSS, inactive global trig caches or symbolic metadata.
Conservative work charge: 64 per local pair update, 32 per suffix
cache miss, 8 per nonidentity table product. All fit the existing
10M arithmetic ceiling or refuse; tensor contraction estimated
FLOPs remain a different cost proxy. No claim of identical actual
hardware operation counts across representations.

## Fresh independent holdout and unchanged frozen failures

Preregistered seed 27010411: nine circuits with four layers of
local noncommuting preparation and a varied-weight noncommuting
tail, on 8, 10 and 12 wires, arbitrary basis inputs and Pauli readouts.
This specifically probes long separable preparation plus interacting
tail, **not generic dense circuits**. Exact causal cone elimination
makes two fresh cases entirely product after slicing; the others
retain 2--8 suffix rotations. No comparison score is inflated.

| Metric | Prior R1/R2 (faster admitted route per query) | Prior R3 | New separator |
| --- | ---: | ---: | ---: |
| Fresh admissions | 9/9 | 0/9 | 9/9 |
| Aggregate paired elapsed | 1.7450 s | n/a (refusals) | 0.13659 s |
| Logical coefficient slots | 24--512 (both routes) | refusals | 90--388 |
| Conservative recurrence work | different proxy | refusals | 3608--32448 |

R3 refuses four fresh cases on arithmetic budget and five on
stack/constant coefficient cap. The separator is **6.86x median,
12.78x aggregate faster** than the measured faster R1/R2 per query.
The separator clears the trig cache before each call. Individual
timing runs, not a statistically robust performance claim. The
new interval diameters are 72x--1208x narrower than the narrower
R1/R2 interval. Every reference agrees with Qiskit Statevector to
1e-12; all nine also contain an independently computed 70-digit
mpmath direct-state reference in the actual returned interval.
The latter is numerical cross-validation, not a second formal proof.

All six original frozen 12-wire dense noncommuting queries still
refuse under 512 slots and 10M declared arithmetic budget. The
separator cuts 23 prefix rotations (10 singleton components and
one 2-wire component, 112 table slots), but 36--44 suffix rotations
still exceed the budget. It is slower on these refusals (1.63--2.62 s
vs R3's 1.02--1.14 s). There is **no frozen benchmark promotion**,
physical gate reduction, quantum speedup or general dense-state
simulation claim. Keep the prior portfolio: some fresh cases have
much smaller R2 peaks and arithmetic estimates are not directly
comparable.

## Reproduction

```sh
PYTHONPATH=src python scripts/benchmark_prefix_separator_r4.py --out fresh.jsonl
PYTHONPATH=src python scripts/benchmark_prefix_separator_r4.py --frozen --out frozen.jsonl
PYTHONPATH=src python scripts/check_prefix_separator_high_precision.py
PYTHONPATH=src python -m pytest -q tests/test_certified_prefix_separator.py tests/test_certified_pauli_recursion.py tests/test_certified_sliced_network_r31.py
```

Local 9/9 scoped regression tests passed including 40 further random
two-wire-component and dense suffix Qiskit references, exact signed
product/basis checks, cap/invalid/no-separator refusal and R3/R31
regression. Benchmark dependencies Python 3.12, NumPy 2.3.5,
Cotengra 0.8.4, Qiskit 2.6.3, Qiskit Aer and mpmath. Existing
source and all earlier receipts remain unchanged.
