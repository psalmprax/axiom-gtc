# AXIOM R21 — continuous quantum geometry and certified observable compilation

## Executive assessment

The inquiry into whether classical enumeration limits our quantum work
has produced three distinct results.

1. For noncommuting continuous-angle qubit circuits, move the Clifford
   frame, retain the symplectic structure of the measured observable,
   and contract only reachable Pauli characters. The resulting exact
   structural identities admit rigorous finite error enclosures.
2. Emit a real, much smaller circuit for a specified observable.
   In the 64-qubit chain benchmark, Qiskit-optimized CX counts
   fell from 95 to 4–22 for five separately measured observables.
   This does not preserve unrelated observables or the whole output
   state. Some slices have greater depth, a meaningful tradeoff.
3. In a separate infinite-dimensional coherent-oscillator model,
   represent a true infinite Fock expansion by six rational
   coordinates. Its phase-space path preserves interference and
   supplies a rigorous finite-Fock projection certificate.

These are representation advances with explicit domains, not proof of
infinite computational power, universal superiority, physical quantum
speed, or a gravity/plasma mechanism. R18 QEC and R20 compiler
defaults are untouched.

## 1. Continuous symplectic observable geometry

Represent the canonical Hermitian Pauli label as
P(x,z) = i^wt(x&z) X^x Z^z, for binary masks x,z. The
symplectic product is x·z' + z·x' mod 2. For a real angle theta
and U = exp(-i theta P/2), the Heisenberg update is

```
U† Q U = Q                                      if [P,Q]=0
U† Q U = cos(theta) Q + i sin(theta) P Q         otherwise.
```

All Clifford gates may be moved into a final exact signed Pauli
tableau while each rotation axis is transported into the input frame.
Angles are stored as exact dyadic/rational radians plus rational
multiples of pi, not rounded to a discrete angle grid. Commuting
identical axes may be combined exactly. This retains noncommutation
rather than replacing it with a classical phase-index coincidence.

### Exact causal cone before any approximation

In backward propagation all reachable Pauli labels lie in the
binary linear span of the initial observable and the activated
rotation axes. If an axis symplectically commutes with the entire
span, its conjugation cannot change any possible term. It can be
removed from the observable-specific circuit. The argument is an
operator identity, independent of the input state. A bounded cone
search falls back to the full circuit if its own work cap is exceeded.

### Exact prefix-state quotient

For a computational-basis input |b>, after the causal slice,
let L_i be the span of the X masks of the rotations remaining
in the prefix. A current Pauli label can contribute to the
measurement only if x belongs to L_i. This follows because every
additional Heisenberg branch can change the X mask only by an
element of L_i.

Further, Z^s stabilizes the prefix state up to its known sign
(-1)^(s·b) for every s in L_i's orthogonal complement. Thus
Pauli labels with identical x and Z masks differing by s can
be combined at this boundary, with the precise phase/sign.
A binary echelon basis computes a canonical representative of
each quotient class; no physical wire is removed from the
actual general circuit by this argument. Disjoint coordinate
components can also factorize because the input is a product
state in the transported Clifford frame.

The quotient is an expectation-equivalence relation on that
specific prefix state. It is not a full operator equality
for arbitrary inputs. Only the causal slice has the stronger
input-independent operator contract.

## 2. Certified continuous approximations

The coefficient arithmetic propagates outward-rounded binary64
intervals. Mathematical pi is enclosed with Machin's identity
and alternating rational arctan series. Rational range reduction
and Taylor remainder bounds enclose sin/cos (including arbitrary
dyadic input angles and exact rational multiples of pi). Basic
arithmetic assumes IEEE-754 round-to-nearest, gradual underflow;
overflow refuses the calculation. The mathematical interval
does not rely on the platform sin/cos implementation.

When a retained-term cap would be exceeded, drop the smallest
bounded coefficients only after structural pruning. For dropped
D = sum_j c_j P_j, the triangle bound is sum_j |c_j|.
For a pairwise anticommuting group, D_group² = sum_j c_j² I,
so its operator norm is sqrt(sum_j c_j²). A verified greedy
partition into such groups tightens the triangle bound.
All upper magnitudes and error bounds are rounded outward.
Dropped expectation contributions accumulate by a telescoping
triangle inequality. Exact equivalence at intermediate prefix
boundaries permits the bounded quotient replacement.

The adaptive routine intersects valid successive intervals
as term capacity is increased. This gives monotonically
non-widening error enclosures; it does not assert convergence
within any fixed compute budget. An uncertified requested
tolerance is explicitly refused. The finite complete Pauli
space remains exponential in general.

## 3. Executed independent tests

- 60 noncommuting four-qubit observable tests against a 75-decimal-digit
  independent forward amplitude replay. Every value lies within
  its interval (accounting for the reference's finite precision).
  Maximum estimate difference 2.06e-16; maximum interval diameter
  3.42e-15.
- 64-data-wire rank-four continuous rotation family with 72 random
  noncommuting axes: five observables certified, peak 255 retained
  Pauli terms, maximum interval diameter 8.84e-12. Its independent
  forward reference has 16 sparse basis words and is much faster
  for this structured state. Naive 512-term propagation and simple
  reachability both refused all five. The quotient is the important
  step here, not a claim that all sparse algorithms are slower.
- 32 independent entangled pairs crossing a 64-wire midpoint,
  with initial Bell-product Schmidt rank 2^32: two global product
  observables verified using independent two-qubit forward evolution.
  Peak 3 retained terms with geometry; the naive 128-term route
  refused both. Initial Bell pair support is 2^32; later local
  continuous rotations remain within a structured pair product.
  The independent pair algorithm is a strong, faster reference.
- Genuine connected 64-qubit, 351-rotation chain, compared to
  Qiskit Aer matrix-product-state simulation with no truncation
  threshold and an independently contracted tensor snapshot:
  350 rotations after exact folding, 10–27 relevant per measured
  observable. Four of five certified at cap 512. The difficult
  one initially had diameter 0.05088; refinement to cap 1024
  (819 peak retained) tightened it to 9.99e-16 and certified all five.
  Cone/quotient contributes concrete mathematical savings:
  4,988 propagation contributions over five queries at the
  initial cap versus 76,917 for quotient without causal slicing.
  The direct MPS comparator had a small max bond (4).
- Weak-angle random noncommuting ten-qubit truncation controls:
  at scale .015 and cap 32, the L1 interval diameter .01135 misses
  a declared .01 tolerance. Anticommuting norm grouping gives
  .00792 and admits the result. At .1 and .6 the tested caps still
  refuse; at .6 intervals reach [-1,1]. This is a genuine
  negative control, not a failure hidden by normalization.

## 4. Actual 64-qubit observable-specific circuit synthesis

The causal slice was materialized as continuous Pauli-RZ circuits
using basis changes, a parity compute/uncompute, and RZ. The
transported Pauli readout is measured in its appropriate local
basis with classical parity; no complete state measurement is
claimed. Both original and sliced circuits are transpiled by
Qiskit 2.6.3 at optimization level 3 to the identical all-to-all
{RZ,SX,X,CX} basis and actually replayed through Aer MPS.
Five readout experiments are considered separately: combining
commuting measurements in one shot is not priced here.
The small unit test additionally compares complete Heisenberg
operator matrices for arbitrary inputs.

| Separate observable | CX original → slice | Total gates | Logical depth |
|---|---:|---:|---:|
| Z31 | 95 → 8 | 992 → 59 | 19 → 20 |
| X31 | 95 → 4 | 990 → 36 | 19 → 13 |
| X30 X31 | 95 → 6 | 994 → 41 | 20 → 23 |
| Z31 Z32 | 95 → 22 | 992 → 108 | 19 → 36 |
| Y31 | 95 → 8 | 991 → 55 | 19 → 20 |

The maximum reference expectation difference on the emitted
circuits is 3.19e-12. Across five independent readouts this
is 475 → 48 CX (89.89% reduction); the total gate count falls
from 4,959 to 299. The best individual CX reduction is 95.79%.
**Four of the five slices have greater depth.** Therefore do not
promote the slice regardless of objective. A depth-sensitive
or hardware-aware compiler needs a separate selection rule,
and connectivity/noise/resource accounting still applies.
This is not a general full-unitary gate-count reduction or an
encoded fault-tolerant logical instruction stack.

## 5. Runtime comparisons and counterexamples

A separate fixed-seed, shallow-chain selected-observable workload
compares identical requested outputs (three expectations). Aer
statevector and MPS numerical outputs agree. Chart outputs include
certified enclosure. Times are two-run medians on one CPU and
include circuit replay/queries or chart compilation/queries.

| Data wires | Aer dense statevector | Certified chart | Aer MPS | Chart vs dense |
|---:|---:|---:|---:|---:|
| 18 | .05748 s | .01971 s | .002537 s | 2.92× faster |
| 24 | 4.99547 s | .01321 s | .004626 s | 378.14× faster |

The 24-wire dense vector has 16,777,216 complex amplitudes.
This is an advantage over materializing that vector for these
specific queries. **The established MPS is 2.86× faster than
the new chart at 24 wires** and 7.77× faster at 18 wires on
these workloads, although this MPS comparison is numerical
rather than interval-certified. Retain the MPS and sparse
backends where suitable. No universal superiority claim.

## 6. The actual infinite-dimensional experiment

A coherent oscillator state has an infinite Fock expansion

```
|alpha> = exp(-|alpha|²/2) sum_(n>=0) alpha^n / sqrt(n!) |n>.
```

A conditional oscillator displacement transforms it as

```
D(delta)|alpha> = exp(i Im(delta*conj(alpha))) |alpha+delta>.
```

For the qubit-oscillator state
( exp(i phi0)|0>|alpha0> + exp(i phi1)|1>|alpha1> )/sqrt(2),
each branch is represented by (Re(alpha),Im(alpha),phi).
Rational displacements and exact quarter-turn rotations
keep these six real rational coordinates exact.

The readout fringe is
exp(-|alpha1-alpha0|²/2) exp(i[phi1-phi0+Im(conj(alpha0)*alpha1)]).
Its real and imaginary parts are the X and Y qubit expectations.
This uses a rigorously enclosed exponential and continuous trigonometry.
A closed displacement loop can finish with equal branch amplitudes
and **different quantum phase**, just as the geometric picture suggests.

| Case | X fringe | Y fringe | Fock cutoff for <=1e-8 observable error |
|---|---:|---:|---:|
| Closed loop, area phase 1 radian | .5403023059 | .8414709848 | 1 |
| Open mixed displacement/quarter-turn path | .6196676799 | -.1687479577 | 19 |
| Large amplitude 40; branch separation .1i | -.1447743494 | .9844238018 | 1970 |

For the large case branch mean photon numbers are 1600 and
1600.01. The Fock distribution has infinite support. A rigorous
Poisson-tail bound uses e^lambda >= lambda^m/m! at m=floor(lambda),
then the geometric ratio upper bound beyond the cutoff.
For orthogonal qubit branches, average their tails. Normalizing
the projected pure state gives trace distance <=sqrt(tail),
so a norm-one observable error is <=2sqrt(tail). At cutoff
1970 the certified tail upper bound is 2.441e-17 and observable
error upper bound is **9.881e-9**.

The representation uses six rational coordinate values instead
of 3,940 truncated complex coefficients (7,880 real scalar
slots). This is a count comparison, not measured memory bytes
or a claim about rational-integer payload overhead. Independent
75-digit overlap and explicit finite Fock projection agreed;
the latter differs by 7.32e-15 on the large case. The two
smaller paths were also independently replayed using explicit
truncated displacement-matrix exponentials at cutoffs 24 and 48.
The projection certificate bounds final projection only, not
the accumulated error of truncating every intermediate evolution.

This shows a concrete useful representation of an infinite
dimensional state family. It does not imply arbitrary
non-Gaussian states, arbitrary qubit/oscillator operations, or
infinitely much extractable information. The branch family is
explicitly restricted and other operations are rejected.

## 7. AXIOM hybrid-model transfer

Two existing trained quantum-transformer RY checkpoint files
are reused unchanged. For eight fixed synthetic hidden inputs
per seed, evaluate all 23 actual RY/CNOT quantum readout features
and one complete 23-component parameter-shift derivative
per checkpoint against the existing dense feature function.
368 features and 46 derivative components agree with certified
enclosures (numeric comparison tolerance 2e-12). Maximum
readout difference 1.56e-15. The certification path is slower
than the specialized original eight-qubit readout. No retraining,
language-model accuracy, perplexity or inference acceleration
claim. The feature check does establish a reusable numerical
verification route for noncommuting continuous phases.

## 8. Reproduction and safeguards

- `src/axiom_gtc/continuous_heisenberg.py`: new continuous Clifford
  frame, causal slice, prefix quotient, interval error and adaptive budget.
- `src/axiom_gtc/coherent_phase_geometry.py`: bounded infinite-support
  coherent branch experiment.
- `scripts/benchmark_continuous_heisenberg_r21.py`: independent
  high precision, sparse, factor, MPS, Fock and circuit benchmarks.
- Two new unittest modules, including arbitrary-input operator
  slice equality, exact phase loops and monotone refinement tests.
- `benchmarks/continuous_heisenberg_r21/validation.json`: all
  measured results, negative controls and per-observable ledgers.
- `scripts/requirements-continuous-heisenberg-r21.txt`: optional
  isolated benchmark dependencies (not runtime deps).

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_continuous_heisenberg_r21.py -v
PYTHONPATH=src python -m unittest discover -s tests -p test_coherent_phase_geometry_r21.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_continuous_heisenberg_r21.py \
    --out benchmarks/continuous_heisenberg_r21/validation.json
```

Local regression: **56 tests passed, 1 skipped (optional torch not installed), and 11 subtests passed**. The R20 GitHub Actions run 52276651418 failed; sampled test (3.12) reported zero execution steps and its log returned HTTP 404. The root cause remains unconfirmed. Local tests are not hosted CI.

No physical quantum hardware or QEC benchmark was modified.
The next challenge is to connect exact observable constraints
to a whole-program multi-observable scheduling and physical
circuit-noise optimization objective, while preserving all
future operations and not merely their currently chosen
readout. Arbitrary state synthesis, universal gate advantage
and real fault tolerance remain outstanding.
