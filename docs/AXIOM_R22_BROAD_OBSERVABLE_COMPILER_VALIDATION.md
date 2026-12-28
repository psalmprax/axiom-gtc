# AXIOM R22 — broad observable compiler validation and resource-aware joint readout

## Assessment

**R21 raw: 6.4/10. R22 corrected: 7.1/10** under the predeclared
general-purpose observable-compiler implementation rubric. These are
not ratings of a physical quantum computer, quantum advantage, or
an arbitrary full-unitary compiler.

A finite panel cannot establish universal superiority. R21's favorable
64-wire demonstration compared one specified observable with the full
circuit. The stronger R22 comparison also removes irrelevant gates on
the conventional side and accounts for compiling multiple observations
together. It exposes substantial R21 losses. The new joint-readout and
resource-constrained portfolio recovers useful wins while retaining a
conventional fallback. It does not turn ties into independent speed wins.

## 1. New implementation

### Joint symplectic slice

Start with the exact Clifford-transported labels of **all** requested
observables. Build their binary symplectic span. When scanning
rotations backwards, an axis that commutes with the span of every
possible propagated word can be dropped. Otherwise retain it and add
its axis to the span. This preserves the Heisenberg pullback of every
requested observable as an operator, including on an arbitrary
coherent input. It does not preserve unrelated observables or
the complete output state.

### Stronger conventional alternatives

The conventional baseline is the best of:
- the original unitary program with the actual readout;
- a backwards gate-wire support cone, retaining original native gates;
- an exact operator-span cone on original-frame Pauli rotations and
  Clifford gates, which retains gates that can affect the propagated
  operator and does not inflate support by transporting every Clifford.

The last baseline is intentionally strong. It suppresses much of R21's
formerly reported advantage over a full program. Equal Qiskit
optimization is applied to all routes.

### Joint measurement chart

For commuting Hermitian Paulis, exactly diagonalize the entire readout
group with Clifford basis changes. The implementation uses a local
X/Y-to-Z basis where possible. Otherwise it selects a Pauli pivot,
reduces it to one Z wire using local Cliffords and CX, clears its
coordinate from the remaining commuting generators, and repeats.
Every original signed Pauli is transported independently through the
emitted gates; the output is a signed Z parity. Dependent generators
and signs are retained.

A commuting group yields reusable measurement outcomes for all the
corresponding parities, including products. Noncommuting group input
is rejected. The compiler compares deterministic qubit-wise commuting
and globally commuting groupings, not an asserted optimal coloring.

### Resource-constrained route selection

The portfolio compares conventional, joint slice and separate R21
slice plans under the same resource accounting. It supports the CX,
maximum-depth, settings and sequential-depth-sum objectives. A matched-
settings selector refuses to increase measurement settings compared
with the selected conventional baseline. The strict Pareto selector
also refuses any increase in CX, total gates, maximum depth or summed
depth. Neither guarantees lower time on a real device.

## 2. Benchmark scope

- 24 static unitary programs across ten families: GHZ, QFT, QAOA,
  hardware-efficient variational ansatz, random Clifford+T, Grover,
  coherent repetition-code correction, mixed-radix arithmetic, spin
  dynamics and dense noncommuting Pauli rotations.
- Two fixed seeds per family plus a 64-wire GHZ, a 64-wire spin
  dynamics chain, and two harder 12-wire programs.
- Six requested observables per program; 144 single-readout
  comparisons. Six observables deliberately include some globally
  commuting but not qubit-wise commuting pairs, local and parity
  readouts. Two additional QFT/QAOA cases use a bidirectional
  linear coupling graph.
- Qiskit 2.6.3, Aer 0.17.2, NumPy 2.5.5, matched all-to-all
  `rz,sx,x,cx` basis and optimization level 3, identical seeds.
  The line cases account for final routing permutations.
- **858 route/group records, 2,990 checked product expectations,
  all agreed.** Max absolute difference 9.20e-12. For modest
  widths up to nine, both zero-input and independent arbitrary
  coherent input were tested. All nonempty commuting products
  were checked in each joint group, determining its joint outcome
  distribution on the tested inputs. Up to 14 wires use numerical
  statevector; the 64-wire structured cases use no-truncation
  Aer MPS. Route records may include identical circuits.
- An initial diagnostic caught Qiskit's all-to-all optimization
  eliding final SWAPs even without explicit routing. Accounting
  for both initial and final reported layouts fixed the benchmark
  comparison. The complete final panel was rerun; the discrepancy
  was in reference comparison, not a verified R21 circuit failure.

This is a diverse, finite, adversarial panel rather than a proof
over all circuits, input states, hardware, observable sets or
compiler implementations. The coherent correction example is
an unencoded unitary test of a small repetition circuit, not a
real noisy QEC benchmark or an R18 improvement.

## 3. Raw R21 against strongest conventional comparison

For each objective, count a win only when its primary metric
strictly decreases, not when tie-breaking selects another route.

| Metric (144 separately requested observations) | R21 wins | Ties | Losses |
|---|---:|---:|---:|
| CX count | 27 | 53 | 64 |
| Maximum logical depth | 38 | 42 | 64 |

| Family | Programs | CX wins / ties / losses |
|---|---:|---:|
| GHZ | 3 | 12 / 6 / 0 |
| Grover | 2 | 0 / 4 / 8 |
| QAOA | 2 | 0 / 12 / 0 |
| QFT | 2 | 0 / 12 / 0 |
| Coherent repetition | 2 | 4 / 0 / 8 |
| Dense noncommuting | 3 | 0 / 1 / 17 |
| Hardware ansatz | 3 | 0 / 0 / 18 |
| Mixed-radix arithmetic | 2 | 0 / 0 / 12 |
| Random Clifford+T | 2 | 11 / 0 / 1 |
| Spin dynamics | 3 | 0 / 18 / 0 |

R21 loses when transporting Clifford frames into wide Pauli rotations
raises parity-computation costs compared with retaining the original
low-weight gates. This is a genuine counterexample to generic
superiority, not a statistical quibble. Even an already-minimal
zero-gate identity readout cannot be strictly improved.

On the two extra line-routed cases (12 observations), raw R21
has 0 CX wins, 11 ties and 1 loss; depth has 4 wins, 5 ties
and 3 losses. The best **joint** portfolio ties the conventional
joint plan for both objectives on both line cases.

## 4. R22 complete multi-observable program comparison

Aggregate CX, gates and depths across the same 24 independent programs.
The sum of per-program maximum depths is a descriptive metric, not
elapsed laboratory time. Settings count distinct circuit/readout setups,
not shots; no claim about shot complexity or calibrated hardware.

### CX priority

| Plan | CX total | Settings | Program wins/ties/losses |
|---|---:|---:|---:|
| Strong grouped conventional | 3746 | 72 | comparator |
| R21 repeated individual slices | 9352 | 144 | 4 / 0 / 20 |
| R22 unrestricted joint portfolio | 3618 | 75 | 7 / 17 / 0 |
| **R22 matched settings** | **3630** | **72** | **7 / 17 / 0** |
| R22 strict Pareto | 3635 | 72 | 6 / 18 / 0 |

The matched-setting gain is **3.10% fewer total CX** on this broad
panel; the strict-Pareto gain is 2.96%. This is much more modest
than a favorable single-observable comparison. Three GHZ cases
and two coherent repetition cases are among the wins, plus two
random Clifford+T programs. The no-loss result is partly by
construction because an already-verified conventional plan is
a permitted fallback. Ties are not counted as speed wins.

### Depth priority

| Plan | Sum of max depths | Settings | Program wins/ties/losses |
|---|---:|---:|---:|
| Strong grouped conventional | 2296 | 72 | comparator |
| R21 repeated individual slices | 3109 | 144 | 10 / 4 / 10 |
| R22 unrestricted joint portfolio | 2177 | 87 | 10 / 14 / 0 |
| **R22 matched settings** | **2214** | **72** | **6 / 18 / 0** |
| R22 strict Pareto | 2214 | 72 | 6 / 18 / 0 |

The matched reduction is 3.57%, without buying additional
readout settings. The unrestricted improvement comes with
more settings, and potentially different experimental cost.
Prefer constrained selection for default comparisons.

## 5. Bounded continuous observables and adversarial noise

At fixed 512 retained Pauli terms and 1e-6 interval tolerance,
113/144 observed expectations are certified; 31 are explicitly
refused. Every returned interval includes the independent
numerical reference to its declared verification tolerance.
The six hard dense-noncommuting/hardware-ansatz programs
admit only 11/36 measurements. In particular, dense noncommuting
admits 0/18 at this budget. This is the main scalability obstacle.
The 64-wire examples are structured, not arbitrary fully
entangled quantum state simulation.

A separate five-case exact density-matrix numerical experiment
uses gate-local depolarization, p per CX and p/10 per single-
qubit gate including RZ, with ideal preparation/readout.
These are unencoded simulated channels, not a calibrated
device, real circuit-level QEC, or a hardware threshold.

Mean absolute error across the same six requested observables,
at p=.005:

| Case | Strong conventional | Raw R21 repeated | R22 matched settings |
|---|---:|---:|---:|
| GHZ | .005788 | ~0 | ~0 |
| Grover | .120568 | .117822 | .120551 |
| QAOA | .013032 | .012525 | .013032 |
| Random Clifford+T | .009020 | ~0 | .001662 |
| Hardware ansatz | .008957 | **.034495** | .008957 |

The hardware-ansatz control shows raw geometry slicing can
make the modeled noise outcome substantially worse.
The fallback repairs that regression here. The exact zero
in the GHZ case comes from a selected observable being
equivalent to a trivial readout after operator transport;
it is not general noise immunity.

Unsupported-domain controls reject measurement/reset and an
arbitrary continuous oscillator Kerr/squeezing/Fock-state
operation. An unobserved-wire H gate can be omitted for a
specific Z readout even though the two output pure states
have overlap squared 1/2. Full-state equivalence is therefore
not part of the observable-slicing contract. R21's coherent
infinite-support family remains valid within its restricted
domain, not a universal continuous-variable simulator.

## 6. Rating (predeclared rubric)

The rubric was written before collecting this broad panel.
Its scope is a **general-purpose observable compiler
implementation**, not scientific priority or physical
quantum supremacy. The scoring summary is reproducible.

| Category | Maximum | R22 earned |
|---|---:|---:|
| Correctness on checked routes/products | 2.00 | 2.000 |
| Raw single-observable CX/depth efficiency against strong baseline | 2.00 | .774 |
| Breadth of supported algorithm/task families | 1.50 | 1.250 |
| Verified joint readout and matched-setting wins | 1.00 | .646 |
| 64-wire verification and hard bounded cases | 1.00 | .653 |
| Certified correctness/refusal | 1.00 | 1.000 |
| Reproducibility and hosted CI | .75 | .500 |
| Routing and physical validation | .75 | .250 |
| **Total** | **10** | **7.072** |

R21 without the new joint-readout credit is 6.426/10 on
this same rubric. The largest deductions are broad efficiency,
hard circuit certification and absent physical validation.
This score is an explicitly subjective implementation rubric
computed from the disclosed test counts, not a statistical
estimate of performance over all imaginable quantum programs.

A 9.5+ implementation rating would require:
1. Consistently improve over the best conventional causal/structural
   optimizer on difficult families, not merely over full circuits.
2. Keep settings, depth, width and circuit noise jointly bounded,
   including realistic topologies and calibrated physical constraints.
3. Certify the hard noncommuting observables at useful budgets.
4. Support broader dynamic/mid-circuit and complete-unitary contracts
   or declare separate supported capabilities, independently verified.
5. Establish encoded real-circuit-noise and hardware validation,
   plus reproducible hosted CI.

## 7. Reproduction and safeguards

`src/axiom_gtc/joint_observable_compiler.py` is opt-in. The
existing R21/R20 defaults and R18 QEC code/benchmarks are untouched.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_joint_observable_compiler_r22.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_joint_observable_r22.py --out validation.json --noise-panel
python scripts/summarize_joint_observable_r22.py validation.json --out summary.json --local-passed
```

The optional benchmark uses the R20 pinned Qiskit/Aer/NumPy
requirements; R22 adds no runtime dependency. The full panel
was executed in three independent index ranges plus the line
and noise range, merged in original order, and compressed
without changing JSON semantics. The `summary.json` and
`rating_rubric.json` remain directly readable. The summary
script accepts either raw JSON or GZip JSON. All individual
route/group counts, products, resource choices, reference
errors, and noise receipts are retained in `validation.json.gz`.

Local regression: **63 passed, 1 optional Torch skip, 11
subtests passed**. Prior R21 GitHub Actions run 52280235907
failed; sampled test (3.12) had zero execution steps and log
download returned HTTP 404. Cause unconfirmed; hosted CI is
not credited as passed. No competition submission, production
branch, QEC benchmark, or physical quantum hardware was changed.
