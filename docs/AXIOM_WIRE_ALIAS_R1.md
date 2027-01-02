# Optional exact wire-alias contraction

Base: corrective PR #9 head 123258d0e78eebaaa9748f7a413a85dee9ab95f2,
with unchanged R31 incumbent. Benchmark and seed protocol is in
benchmarks/wire_alias_r1/objective.txt.

A CNOT satisfies the exact tensor identity
T(c',t',c,t) = delta(c',c) delta(t',t XOR c). The control index is
reused rather than copied through a four-index leaf. Many local tensors
may share the control index; it is retained until its last consumer.
SWAP is a wire-label permutation and needs no nontrivial tensor.
Both transformations apply independently to the bra and ket. The
existing directed complex error ledger is unchanged. The singleton
fully fixed scalar-leaf case bypasses the path planner and still
checks the coefficient cap and uses the existing interval evaluator.

This is opt-in via wire_aliases=True on certified_sliced_expectation.
The incumbent is preserved for cases where the extra peak slots or
runtime would outweigh FLOP reduction. Repeated-seed planning uses the
same optional random-greedy 32-repeat budget in each representation.

## Equal-budget local results

The cap remains 512 **logical coefficient slots**, with 10M estimated
contraction FLOPs and 65,536 slices. Identical greedy+random-greedy
methods and target sizes; deterministic random-greedy seed 8260102;
NumPy 2.3.5, Cotengra 0.8.4 and Qiskit 2.6.3. All 25 jointly admitted
queries per route contained the separate Qiskit reference inside the
actual reported interval, without even the comparison tolerance.

| Panel | Admissions (old/new) | Aggregate matched estimated FLOPs (old/new) | Aggregate elapsed s (old/new) |
| --- | --- | --- | --- |
| 12 fresh 4/6/8 wire | 12/12 | 100,952 / 34,510 | 1.310 / 1.005 |
| 12 additional dense-angle holdouts, 3/4/5 wire | 12/12 | 27,718 / 13,722 | 1.197 / 0.912 |
| 7 formerly difficult frozen queries | 1/1 | 1,678,336 / 9,304 | 8.430 / 0.243 |

The 12-wire hardware-ansatz frozen query is 180.39x lower estimated
FLOPs and 34.72x faster in this paired local run. Both implementations
use 448 peak logical slots. The new interval diameter is 1.54e-11 and
contains the independently computed -0.004438356924276705 reference.
The six other dense noncommuting frozen queries **still refuse** under
the identical budget; no additional admission or benchmark-score
change. The fresh panels have 24/24 lower estimated FLOPs but five
increase peak (still under cap), two run slower. All 12 additional
holdout references are nonzero. Timing includes planning and interval
evaluation, excludes Qiskit reference computation; wall-time figures
are individual measurements, not statistically robust speed claims.
Not process RSS, not physical gate reduction, and not quantum advantage.

Reproduce from repository root with installed optional planner and
Qiskit/Aer dependencies:
```
PYTHONPATH=src python scripts/benchmark_wire_alias_r1.py --out fresh.jsonl
PYTHONPATH=src python scripts/benchmark_wire_alias_r1.py --dense-holdout --out holdout.jsonl
PYTHONPATH=src python -m pytest -q tests/test_wire_alias_network.py tests/test_certified_sliced_network_r31.py
```

Local tests passed 5/5, including 24 fresh mixed-gate arbitrary-basis
Qiskit reference checks per route, repeated-control and asymmetric SWAP,
tiny-cap refusal, and the original contraction test suite. An initial
new SWAP test exposed a singleton root numbering defect; the explicit
scalar plan corrected it before acceptance. No physical hardware or
larger dense state execution has been established.
