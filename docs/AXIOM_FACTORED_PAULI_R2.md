# Exact rank-two Pauli-branch network (opt-in)

Base: AXIOM-GTC corrective PR #9 f42a4acbe08b88b58d27ebfe23db6602f278545c.
The existing wire alias route is unchanged. The new
`certified_factored_expectation` is an alternative, not a promotion.

Write a Hermitian Pauli as P = i^h X^x Z^z, h=popcount(x&z).
Then exp(-i a P/2) is a sum over a binary branch flag f. For f=0,
the amplitude is cos(a/2) and all output bits equal their input bits.
For f=1, the amplitude is -i sin(a/2) i^h, each x bit flips, and each
z bit multiplies the input by its exact parity phase. Share the flag
across rank-three XOR and rank-two phase factors. The exact signed
Clifford pullback reduces circuit rows and transports the observable
before contraction; existing exact joint observable cone discards
only proved commuting rotations. Use the existing directed radius
ledger and no approximation. Single-qubit and cheap diagonal
two-qubit leaves are kept dense.

## Matched experiment

512 logical live coefficient slots; 10,000,000 estimated contraction
FLOPs; 65,536 slices; greedy and seeded random-greedy 32-repeat
planner with the same four target sizes. Existing wire-alias path
selection remains the comparator (minimum FLOP admissible plan;
does not claim every alternative tree was exhausted).

On 12 independent fresh, mixed noncommuting, 3/4/5/6-wire cases
(seed 340127, including arbitrary computational-basis inputs):

- Alias: 10/12 certificate admissions. Factorized: **12/12**.
- Both newly admitted cases fit the original resource policy:
  5-wire: interval width 3.661985611e-05 -> 9.334737844e-12,
  44,288 estimated FLOPs at 448 slots.
  6-wire: interval width 1.862277709e-06 -> 9.142936408e-12,
  108,224 estimated FLOPs at 512 slots.
- Every fresh reference is nonzero and contained in both routes'
  actual reported intervals, including refused old broad intervals.
- Interval reduction ranges from 31.59x to 3,922,966x; six cases
  lower estimated FLOPs, six raise them. Four no higher peak,
  seven lower local elapsed time. The 6-wire cases can be much
  more expensive than the alias route. Keep the existing route
  wherever its certificate and performance are preferable.

All six targeted 12-wire dense noncommuting frozen queries **remain
refused**. The factorization yields fewer leaves in every query
(971--1232 down to 378--454), and smaller cap-compatible minimum
sampled estimated FLOP counts (considering coefficient cap only,
not necessarily slice cap). Even the best candidate remains
3.064e19 estimated FLOPs, far above 10M. These are heuristic path
results, not lower bounds on any algorithm. Total planning elapsed
for the six refusals was lower in this one run, but no successful
additional frozen contraction, compiler rating, physical gate
reduction, hardware reliability or quantum advantage is claimed.

Reproduce with Cotengra 0.8.4, NumPy 2.3.5, Qiskit 2.6.3 and
Qiskit Aer installed:
```sh
PYTHONPATH=src python scripts/benchmark_factored_pauli_r2.py --out fresh.jsonl
PYTHONPATH=src python scripts/benchmark_factored_pauli_r2.py --frozen --out frozen.jsonl
PYTHONPATH=src python -m pytest -q tests/test_factored_pauli_network.py tests/test_wire_alias_network.py tests/test_certified_sliced_network_r31.py
```
9/9 regression tests passed, including every explicit 2-wire
rank-two matrix entry, 24 independent signed arbitrary-basis
statevector cases, identity/scalar cases, and budget/invalid refusal.
The new software is separate from all frozen benchmark receipts.
