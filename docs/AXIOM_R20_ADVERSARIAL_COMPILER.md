# AXIOM R20 — adversarial test of universal compiler superiority

## Executive finding

**Universal superiority is disproved for frozen R19.** It is a useful
structure-aware compiler, not a universal circuit optimizer. A simple exact
counterexample emitted nine gates in R19 despite the correct circuit being
the identity. Stronger conventional whole-program normalization defeats
R19 on multiple shift-heavy programs.

The R20 corrective portfolio includes that conventional optimization,
a bounded exact affine/signed-phase synthesis route, and the original
two-chart compiler. It retains the cheaper verified representation
without changing the original R19 or R18 defaults.

On 21 arithmetic workload comparisons for which external optimized
circuits were independently checked, R19 won 10, tied 3, and lost 8.
R20 won 10, tied 11, and lost 0 under the declared ranking. Two additional
64-data comparisons are external gate-resource counts only (with
independent sampled validation of the internal gates): one win and one
tie for R20. Four out-of-dialect quantum circuit families are not supported
by the R19 instruction language and receive no R19 advantage claim.

## 1. Corrective construction and mathematical counterexample

The R19 register encodes valid x modulo N=2^a q with an odd high
digit modulus q. Its control inputs are read-only. Consecutive
controlled modular shifts commute and can be collected into one
translation coefficient per control. Each coefficient is reduced
modulo N and represented by its binary powers of two. This is valid
on the invalid padded digits too: those translate only the low
register modulo 2^a, which divides N.

For q=3, three repetitions of a controlled +2^a shift are
exactly identity, even with the control in a coherent superposition.
Frozen R19 emits 9 gates, including 6 Toffoli-like gates. The corrected
compiler emits zero. No compiler can strictly improve the gate count
of an identity circuit already represented by zero instructions.

R20 further cancels adjacent identical diagonal predicates. For a
small complete semantic table (at most nine input wires by default),
it independently tests whether the unsigned permutation is affine
over GF(2). If so, it builds the affine map by invertible binary row
operations and synthesizes its exact input phase using Boolean
algebraic normal form. Nonaffine and over-budget instances are not
silently approximated. Invalid input instructions are rejected before
normalization. A fixed upper cap of 12 input wires prevents accidental
unbounded table enumeration.

The portfolio ranks internally by the R19 gate-cost proxy, with the
conventional candidates available even if CRT synthesis is disabled.
It is an optional additional entry point, `compile_semantic_portfolio`;
the existing R19 `compile` and sparse engine behavior are unchanged.

## 2. Matched independent compiler benchmark

Tested packages: Qiskit 2.6.3, PyZX 0.10.3, Qiskit Aer 0.17.2,
NumPy 2.5.5. These are the exact installed versions, not a claim that
every latest proprietary or public optimizer has been beaten.

The comparison uses identical operation semantics and clean-scratch
conditions. The external basis is {CX,H,S,Sdg,T,Tdg,X,Z}. The
all-to-all resource panel uses Qiskit optimization level 3 with
fixed transpiler seeds, and PyZX full optimization followed by
the same Qiskit pass where the **entire case** has at most 600
source gates (12 of 23 cases). Larger cases use Qiskit only for
both routes. The ranking criterion is lexicographic T-count,
CX-count, logical depth, and total gates; it is not wall time,
hardware quality, or a fault-tolerance proof. PyZX can trade lower
T-count for increased CX-count, so the chosen counts need not
be lowest on every individual axis.

For each program, compare frozen R19 binary, frozen R19 adaptive,
strong conventional (normalization/affine allowed without persistent
CRT), and R20 semantic portfolio. Both conventional candidates
receive the same external optimization; the best externally ranked
conventional result is the comparator. All route costs and individual
optimization attempts are preserved in the JSON.

| Panel | Frozen R19 win/tie/loss | R20 win/tie/loss |
|---|---:|---:|
| 21 externally verified programs | 10 / 3 / 8 | **10 / 11 / 0** |
| 2 wide resource-only programs | 1 / 0 / 1 | 1 / 1 / 0 |
| Combined descriptive counts | 11 / 3 / 9 | 11 / 12 / 0 |

No percentage of universal workload space can be inferred from this
chosen adversarial set. The zero-loss count is also partly a consequence
of a selector that retains a conventional fallback on these inputs.
No universal dominance theorem follows, and future programs might
have different optimal tradeoffs.

### Selected externally optimized cases

Counts below are actual emitted T/Tdg and CX after the matched external
optimization, not the earlier R19 proxy (seven T per CCX).

| Workload | Best conventional T | Frozen R19 T | R20 T | Conventional CX → R20 CX |
|---|---:|---:|---:|---:|
| Periodic identity | 0 | 36 | 0 | 0 → 0 |
| Repeated shift | 22 | 314 | 22 | 35 → 35 |
| Commuting two controls | 24 | 460 | 24 | 26 → 26 |
| Fresh q=3 residue phases | 820 | 278 | 278 | 2674 → 690 |
| Fresh q=5 residue phases | 3737 | 968 | 968 | 3902 → 966 |
| Fresh q=7 residue phases | 2869 | 890 | 890 | 2939 → 892 |
| Fresh q=9 residue phases | 16170 | 7492 | 7492 | 16590 → 7298 |
| Frozen 12-data, 24 phase rounds | 7010 | 1692 | 1692 | 7596 → 1866 |
| Frozen 12-data, mixed rounds | 3432 | 2200 | 2200 | 3710 → 2390 |
| Frozen 12-data, segmented | 4656 | 2116 | 2116 | 5054 → 2314 |
| Frozen 64-data, phase (counts only) | 26808 | 6166 | 6166 | 29128 → 6658 |

The representative 12-data phase workload has 75.86% fewer T gates,
75.43% fewer CX gates, and 79.39% lower external depth (11,578 → 2,386).
The wide 64-data phase resource case has 77.0% fewer T gates but
requires extra control/scratch wires. It was not independently
simulated after external optimization; do not present its external
gate count as a validated full quantum execution.

The q=5,7,9 controls again refute a privileged 2/3 claim. The value
comes from preserving coprime arithmetic factors. The conventional
semantic optimizer is decisive on translation-only programs;
e.g. the previously reported 12-data 64-shift R19 improvement
is superseded by stronger normalization (1,146 → 234 monomial gates).

## 3. Real routing constraint

Separate small 11-total-wire test on a bidirectional linear chain.
Both circuits start from the same identity placement, use Qiskit
level 3 and the same exact gate basis. Output layout is accounted for
independently in the statevector oracle; every CX is verified adjacent.

| Metric | Conventional | R20 |
|---|---:|---:|
| CX | 1665 | 585 |
| T/Tdg | 491 | 216 |
| Logical depth | 1676 | 560 |
| Total gates | 2399 | 891 |

This is 64.86% fewer CX and 66.59% lower routed logical depth.
Both output vectors match, with maximum L2 error below 4e-14.
This is one synthetic topology, not a calibrated physical device.

## 4. Modeled circuit noise, not QEC

Independent Aer density-matrix calculation on a small unencoded
coherent input. Both paths use the same uniform, gate-local
depolarizing channel, with one-qubit error probability p/10 and
CX error probability p. Preparation and terminal observation
are ideal. No shot noise; fidelity is computed from the density matrix.

| p on CX | Conventional fidelity, phase workload | R19/R20 fidelity |
|---:|---:|---:|
| 0 | 1.000000 | 1.000000 |
| .001 | .835043 | .846549 |
| .005 | .408801 | .438058 |

At p=.005 the structured route gains 2.93 percentage points of modeled
state fidelity, not universal noise immunity.

The periodic identity counterexample is especially important:
with p=.005, frozen R19's unnecessary gates reduce fidelity to .841275,
whereas the zero-gate traditional and corrected paths retain 1.0.
The model is deliberately limited; it has no noisy syndrome extraction,
physical recovery, leakage, correlated faults, hardware calibration, or
logical fault-tolerance claim. R18 QEC is untouched.

## 5. Correctness audit

- 674,816 internal signed basis-route checks over the 23 programs,
  with exhaustive small data/control states including padded encodings,
  sampled wide states, and clean scratch. Counts include the repeated
  verification of identical candidate circuits.
- External gate outputs: 132 independently verified route/pass entries;
  8 wide external resource-only entries. These counts include reuse of
  identical routes; they are not 140 distinct physical circuits.
- Modest external outputs tested by two arbitrary complex
  clean-ancilla input superpositions and independent integer oracle.
  Larger but <=32-wire outputs verified by coherent selected amplitudes
  and independent norm contractions from Aer matrix-product-state snapshots.
  Max verified phase-aligned L2 error 5.53e-10.
- During development, Aer 0.17.2 `save_amplitudes` returned zero values on
  a 25-wire case even though sampled computational outputs were correct.
  The final verifier does not use this API for that panel: it
  contracts the returned MPS tensors itself, including norm and mass
  on the expected support. All final included checks passed.
- Separate GHZ, QFT, arbitrary variational rotations and random
  Clifford+T examples run through Qiskit and compare the |0> output
  statevector; the R19 arithmetic dialect cannot accept them. They are
  explicit unsupported-domain controls, not additional R20 wins.
- Final regression: 66 tests and 21 subtests passed (6 R20, 7 R19,
  4 existing virtual-quantum and 49 frozen-QEC/R15–R18 tests).
  The one warning concerned the installed pytest plugin's deprecated
  API, not a failed test. The complete validation transcript is included.

## 6. Reproduction

Install the isolated optional requirements, not the project's base runtime
environment:

```bash
python -m pip install -r scripts/requirements-mixed-radix-r20.txt
PYTHONPATH=src python -m unittest discover -s tests -p test_mixed_radix_portfolio_r20.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_mixed_radix_r20.py --out benchmarks/mixed_radix_r20/adversarial_results.json
```

The full benchmark was run as three independent index ranges plus the
noise/routing panel, then merged in original order. The script's default
execution runs all of them. The evidence JSON records the installed
versions, complete operation sequences, chosen routes, source and
external resources, correctness receipts, and density/routing results.

The preceding GitHub R19 Actions run (52273636763) failed; a sampled
test job had zero steps and the log download returned HTTP 404. The
root cause remains unconfirmed. Do not equate local verification with
hosted CI success.

**Decision:** retain the R20 semantic portfolio as opt-in. We can make
the compiler substantially more robust within its supported arithmetic
dialect; universal superiority, real hardware fault tolerance,
independent external algorithmic competition on general quantum workloads,
and hybrid LLM improvement are not established.
