# AXIOM R19 — representation-first mixed-radix reversible circuits

## Decision and scope

The Bendall/Lambda lattice audit suggested preserving separable arithmetic
coordinates before compiling into qubits. The mechanism below is the Chinese
remainder theorem, reversible arithmetic, and phase preservation; it does not
depend on the unverified physical claims of the Plasmoid Unification Model.
This is an experimental, opt-in compiler and simulator extension, not a new
QEC code, evidence of physical quantum advantage, or a full quantum compiler.

R18 (GitHub stage parent `702252195b85d12b4d0322ccdd42889a9b0a08a4`) remains
the frozen QEC baseline. No stabilizers, check schedules, recovery algorithms,
competition circuits, existing model weights, or prior defaults are changed.

## 1. Algebraic construction

For an odd q, let N = 2^a q and let s = inverse(2^a) mod q. An ordinary
binary register with a low bits and ceil(log2(q)) high bits represents
valid integers as x = l + 2^a h, where 0 <= l < 2^a and 0 <= h < q.
The alternate chart is

```
E(l,h) = (l, (h + s*l) mod q)
         = (x mod 2^a, s*x mod q).
```

E has inverse subtracting s*l from the second coordinate. On padded
high-digit codes h >= q, E is the identity. Both charts have the same
data width. Every operation below is defined on the padded subspace as
well, so the unitary is well-defined on the full binary register.

In the alternate chart a controlled modular shift by 2^j becomes

```
l <- (l + 2^j) mod 2^a
t <- (t + s*2^j) mod q
```

independently when the external control is set. The high-digit phase
predicate x mod q == r is simply t == s*r mod q. Multiplication by
nonunits modulo N has not been made reversible by magic digit rules.

An ordinary encoded high-bit phase is not necessarily local in the
alternate chart. It is implemented by converting to the ordinary
representation and back or by switching the chart at that program
boundary. Low-bit phases are common to both charts.

## 2. Implemented compiler

- Actual X/CX/CCX/Z/CZ/CCZ reversible gate instructions, not just
  arithmetic identities. CCZ exports as H/CCX/H in standard OpenQASM 2.
- Ordinary comparator `binary` uses shared clean carry prefixes rather
  than independently decomposing every carry, with the cheaper of
  direct Boolean ANF phase synthesis (where bounded) and a temporary
  coordinate conversion for each residue phase.
- Fixed `crt` retains the alternate representation across operations
  and includes both initial and final conversion.
- `adaptive` does dynamic programming across the two coordinate
  charts, charging each conversion and retaining the cheaper fixed
  fallback when appropriate. The cost score is 7 for CCX/CCZ and 1
  for each Clifford primitive, a transparent proxy, not hardware time.
- For high registers of two or three bits, exact shortest-path search
  over local high-digit permutations evaluates controlled gates and
  their decompositions. For wider high digits, Gray-path synthesis
  provides a reversible fallback. This does not claim global circuit
  optimality. Conservative cancellation reduces gates that are
  identical and can commute across intervening gates.
- Existing `SparseQuantum` adds a bounded, atomic signed-permutation
  execution method. Its original Clifford operations remain unchanged.
  Every admitted instruction consumes the existing step budget, and
  malformed or over-budget requests leave the input unchanged.

The reference masks and scratch allocation are intentionally explicit.
A clean scratch prefix is used only while live and is uncomputed.
Report actual input/control/clean-scratch wires, not just data qubits.
No implicit ternary hardware or hidden nonunitary truncation is used.

## 3. Circuit-level comparison

All rows compare the same mathematical program and same data/control
input semantics. Each has three routes (binary, fixed alternate and
adaptive). Small panels exhaust every data and control basis input,
including invalid padded encodings, with clean scratch. The 64-data
rows use 160 fixed-seed/boundary inputs per route, not exhaustive
verification of 2^64 states. Depth here treats CCZ as one declared
primitive; the JSON also records standard QASM instruction count/depth
with CCZ decomposed.

| Data wires | Odd factor | Workload | Binary → adaptive gates | Binary → adaptive CCX/CCZ | Logical depth | Active wires |
|---:|---:|---|---:|---:|---:|---:|
| 12 | 3 | 1 shift | 15 → 15 | 10 → 10 | 15 → 15 | 19 → 19 |
| 12 | 3 | 12 shifts | 198 → 198 | 132 → 132 | 191 → 191 | 25 → 25 |
| 12 | 3 | 64 shifts | 1206 → 1146 | 804 → 724 | 1167 → 922 | 25 → 24 |
| 12 | 3 | 12 phase rounds | 932 → 250 | 592 → 130 | 807 → 157 | 22 → 21 |
| 12 | 3 | 24 phase rounds | 2006 → 584 | 1280 → 318 | 1790 → 414 | 25 → 24 |
| 12 | 3 | 12 mixed rounds | 988 → 662 | 624 → 400 | 859 → 543 | 24 → 23 |
| 12 | 5 | 12 phase rounds | 2788 → 604 | 1640 → 350 | 1823 → 353 | 26 → 25 |
| 12 | 7 | 12 phase rounds | 1949 → 469 | 1602 → 320 | 1689 → 315 | 26 → 25 |
| 12 | 9 | 8 phase rounds | 11745 → 2167 | 8832 → 1590 | 9016 → 1578 | 26 → 25 |
| 64 | 3 | 32 shifts | 3258 → 3258 | 2172 → 2172 | 3237 → 3237 | 124 → 124 |
| 64 | 3 | 16 phase rounds | 7452 → 1842 | 4926 → 1176 | 6602 → 1695 | 128 → 127 |
| 64 | 3 | 16 mixed rounds | 7521 → 4881 | 4968 → 3200 | 6657 → 4048 | 129 → 128 |
| 12 | 3 | segmented binary / residue / binary | 1358 → 678 | 860 → 400 | 1223 → 539 | 25 → 25 |

The segmented case is an adaptive routing positive control: fixed CRT is worse (1,282 Toffoli-like gates) than binary (860), while choosing representation at operation boundaries gives 400.

The 24-round 12-data example removes 75.16% of Toffoli-like gates and
76.87% of primitive logical depth; gate count falls 70.89%. The
64-data residue-heavy example removes 76.13% of Toffoli-like gates,
with real accounting requiring 127 active wires (data, controls,
and ancillas). This is not a 64-wire physical implementation.

Short shift-only programs do not benefit. The q=5,7,9 controls have
similar or greater relative savings. The 2/3 pair is useful but
not intrinsically superior; mathematical factorization is the reason
for savings. These comparators are internal differently optimized
representations, not a competition against established industrial
quantum compilers. Programs deliberately include operations that
expose the structure; broader application benchmarks are outstanding.

## 4. Correctness and simulator transfer

The independent benchmark executor reconstructs the mathematical
reference directly with integer modular arithmetic, and interprets the
gate netlists using bit masks and signed phases. All small basis
inputs include the padded high-digit states; scratch returns to zero.
The 13 panels completed 984,480 signed basis-route checks. Three random normalized complex superpositions were independently
replayed on both routes using statevector gate operations, including
H/CCX/H decompositions. Maximum amplitude difference was 4.72e-16,
with zero residual clean-scratch leakage.

The same gate lists were executed through the actual AXIOM-GTC
`SparseQuantum` engine on 12 and 64 **total virtual qubits**.
This is different from the 12/64 **data-wire** rows above.

| Total virtual wires | Arithmetic data wires | Support | Binary → adaptive all gates | Binary → adaptive CCX/CCZ | Active wires |
|---:|---:|---:|---:|---:|---:|
| 12 | 6 | 256 | 444 → 162 | 264 → 70 | 12 → 11 |
| 64 | 31 | 2048 | 1821 → 587 | 1191 → 363 | 63 → 62 |

Every supported complex amplitude, including its sign and denominator,
agreed exactly with the mathematical oracle. Both states preserve
exact probability mass 1. This is bounded exact sparse execution,
not arbitrary fully entangled 64-qubit simulation. Five-run median CPU replay was approximately 2.51× faster for the 12-wire case and 2.98× for the 64-wire case in the final receipt. These timings describe only the sparse workload on this computer, not physical quantum latency.

Seven new unittest methods (including six full-basis and five conversion
subcases) passed, along with four existing virtual-quantum benchmarks
and 49 R18/R17/R16/R15/frozen-QEC regression tests. No QEC result
was changed. The new tests use stdlib unittest so they can be discovered
by the project's existing test entry point.

## 5. Reproduction and artifacts

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_mixed_radix_circuit_r19.py -v
PYTHONPATH=src python scripts/benchmark_mixed_radix_r19.py --out benchmarks/mixed_radix_r19
```

The benchmark requires NumPy. The compiler and sparse engine use the
standard library. `benchmarks/mixed_radix_r19/mixed_radix_r19_results.json`
contains all programs, route costs, sampled/exhaustive verification
counts, standard QASM depths, simulator timings, and netlist hashes.
The matched 12-data baseline/adaptive QASM files are included.

## 6. Next research question

The next step is to identify where real AXIOM-Q compiler workloads
and the hybrid quantum model contain a compatible residue/phase
operator chain, compare with strong outside compilers and generic
optimization, and evaluate logical encoded synthesis/routing and
circuit-noise costs. The current R18 code represents 12 logical qubits;
a 24-wire arithmetic example cannot simply be placed into that code
without accounting for all scratch and controls. This work has not
yet changed code distance, physical decoder error rate, hardware
latency, DQI width, or LLM accuracy. The frozen results remain the
baseline.
