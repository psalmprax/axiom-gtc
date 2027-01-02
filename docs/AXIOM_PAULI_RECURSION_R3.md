# Exact bounded memoized Pauli expectation

Base PR #9 b4cb25324799dffb48cf8f85e60be5aba7823115. All R1 wire-alias
and R2 factored Pauli routes are preserved. This alternative computes
one exact continuous-angle observable using outward interval arithmetic,
not a new general state simulator or quantum advantage.

For a Clifford-input-frame rotation exp(-i a P/2), the expectation
recurrence on a preceding prefix V is commutation-dependent:
if P and Q commute, keep Q; if they anticommute, pull back to
Q*cos(a) + i*P*Q*sin(a), with the exact canonical sign of i*P*Q.
At each prefix, remove only X masks outside the exact reachable affine
span, and quotient stabilizing Z masks by the existing signed prefix
relation. The interval evaluation traverses this recurrence depth-first
rather than storing the entire expanded Pauli operator. Bounded LRU
memoization caches subquery intervals keyed by prefix and canonical
Pauli. No nonzero coefficient is truncated, no external coefficient
storage is used. Work/cap refusal returns the full [-1,1] interval.

The 512 logical coefficient slot accounting reserves four trig interval
endpoints plus two saved interval endpoints per retained rotation,
and 32 temporary arithmetic slots. Each memo entry uses two slots.
It does not represent process RSS, Python objects, symbolic integer
metadata, global inactive trig cache, or rational trig-preparation
temporaries. Conservative arithmetic charge: 32 scalar operations per
cache miss, including commuting nodes; refuse above 10M. The R1/R2
tensor planner's estimated contraction FLOPs count a different proxy.
All routes obey their own declared work ceiling, but the counts are
not interchangeable performance measures.

## Independent fresh panel and six prior refusals

The seed 27010301 panel was frozen before execution. Nine fresh dense
noncommuting circuits on 8, 10 and 12 wires contain varied-weight Pauli
rotations, Clifford gates and arbitrary computational basis inputs.
All nine routes admitted the same observables under 512 slots and 10M
declared work. Qiskit Statevector references agree within 1e-12; the
higher precision new intervals are sometimes narrower than Qiskit's
binary64 roundoff. Separate 70-digit mpmath direct-state computation
contained within the actual new interval on every case. This is an
independent numerical reference, not a second formal interval proof.

| Matched fresh metric | Faster R1/R2 per query | Recursion |
| --- | ---: | ---: |
| Admitted | 9/9 | 9/9 |
| Aggregate elapsed, original order | 2.7133 s | 0.03825 s |
| Aggregate elapsed, separate recursion with trig cache cleared | 2.7133 s | 0.16297 s |

Cold trig-cache replay reproduces the same exact interval endpoints.
The conservative measured speedup is 6.57x median, range 1.55x--63.80x,
16.65x aggregate, compared with earlier faster prior route in each
case. The original warm-order speedup was 35.28x median, but can
benefit from cached angle certificates. These are individual local
timings, not statistically robust production speedups. Against even
the narrower prior interval, the new interval is 157.77x--11,845x
narrower. The new method often uses more logical slots: 8/9 reach
512, retaining prior routes is necessary. `pareto_receipts` is an
offline descriptive Pareto selector for already independently
validated matched-workload receipts (elapsed, logical coefficients,
width; per-route work caps). It does not execute extra routes or
automatically promote a winner. Recursion is on the measured front
in all nine; previous routes also remain on the front.

All six earlier frozen 12-wire dense noncommuting queries still refuse
at 10M arithmetic units with the bounded memo saturated. Old R1/R2
negative evidence remains unchanged. This experiment supplies a
practical alternate route, not a solution of those six hard circuits.
No compiler rating change, physical gate reduction, quantum speedup,
or general dense-state simulation claim.

## Reproduction

```sh
PYTHONPATH=src python scripts/benchmark_pauli_recursion_r3.py --out fresh.jsonl
PYTHONPATH=src python scripts/benchmark_pauli_recursion_r3.py --frozen --out frozen.jsonl
PYTHONPATH=src python scripts/benchmark_pauli_recursion_r3.py --cold-recursion-only --out cold.jsonl
PYTHONPATH=src python scripts/check_pauli_recursion_high_precision.py
PYTHONPATH=src python -m pytest -q tests/test_certified_pauli_recursion.py tests/test_factored_pauli_network.py tests/test_wire_alias_network.py tests/test_certified_sliced_network_r31.py
```

Local 12/12 regression tests passed including 40 further independent
Qiskit arbitrary-basis comparisons, exact Clifford signs, cap refusal
and all prior contraction tests. Evidence files retain every fresh
and frozen outcome; no default dispatch change. Dependencies for
benchmark: Python 3.12, NumPy 2.3.5, Cotengra 0.8.4, Qiskit 2.6.3,
Qiskit Aer and mpmath.
