# R36: coherent amplitude amplification in an exact search geometry

## Result and mathematical scope

The implementation treats an actual coherent search state rather than
relabeling classical candidate selection as Grover. The phase oracle is
\(O=I-2P\), where P projects onto marked candidates. With initial complex
state \(|s\rangle\), the diffusion is \(D=2|s\rangle\langle s|-I\).
No intermediate measurements occur during k iterations of \(G=DO\).

Let p = \(\langle s|P|s\rangle\), θ = atan2(√p,√(1−p)). For 0<p<1 define
normalized projections \(|g\rangle=P|s\rangle/\sqrt p\) and
\(|b\rangle=(I-P)|s\rangle/\sqrt{1-p}\). These are orthonormal, including
arbitrary original complex phases. The span is invariant:

\[
G\begin{pmatrix}|g\rangle & |b\rangle\end{pmatrix}
=\begin{pmatrix}|g\rangle & |b\rangle\end{pmatrix}
\begin{pmatrix}1-2p&2\sqrt{p(1-p)}\\-2\sqrt{p(1-p)}&1-2p\end{pmatrix}.
\]

Therefore \(G^k|s\rangle=\sin((2k+1)\theta)|g\rangle+
\cos((2k+1)\theta)|b\rangle\). Both **signed** coefficients matter; a
probability-only representation loses the ability to reconstruct relative
phase. The p=0 state is unchanged, and p=1 has phase (−1)^k. This is the
ordinary amplitude-amplification invariant subspace, generalized here to
positive nonuniform product priors and complex amplitudes. The reduction
is exact algebraically; numerical execution uses float64/complex128.
It does not imply a space-efficient representation for arbitrary subsequent
operators, arbitrary search predicates, or all quantum dynamics.

## Frozen circuit-program search

The search programs are fixed-length CNOT gate words, marked by exact
equality of their entire binary-linear transformation to a held-out target.
Every accepted witness is independently checked by basis-column propagation.
Positive integer per-position weights define the prior. Dynamic programming
over full invertible linear states computes exact weighted marked mass by
backward path aggregation, using the CNOT involution. If m(d,s) is the
integer weight of marked suffixes from state s at position d, then
m(d,s) = Σ_g w(d,g) m(d+1,g(s)); the terminal mass is 1 only at the target.
Replace every weight by 1 for the exact marked count. The table supports
direct classical sampling conditioned on either orbit using integer branch
weights. This also supplies a strong, independently testable classical
baseline; an **unknown-count** Grover schedule itself does not use p.

Primary protocol and held-out seeds are in [R36_AMPLIFY_PROTOCOL.md](R36_AMPLIFY_PROTOCOL.md).
The separate fixed-query-budget control was preregistered before generating
its independent cases ([protocol](R36_AMPLIFY_FIXED_BUDGET_PROTOCOL.md)).

| Result | Verified value |
|---|---:|
| Primary dense cases, including empty/all-marked controls | 14 |
| Additional independent dense held-out cases | 12 |
| Tested coherent iterations per finite case | 0,1,2,3,7,15 |
| Maximum coordinate discrepancy over both panels | 2.69e−15 |
| Primary maximum marked-probability discrepancy | 2.35e−14 |
| Forward-column vs backward-row independent exact count/mass audit | 28/28 |
| Raw successful witnesses and query accounting audited | 1,176 trials |
| Tampered count/witness/counter controls rejected | 4/4 |
| Focused tests | 7/7 |

The dense oracle mask was separately cross-checked against complete basis
propagation on every primary finite candidate. No approximate acceptance.
The empty target has zero marked count and the randomized search returns
inconclusive, not a proof of absence. The table, not a failed randomized
search, proves absence for this finite family.

## Conceptual oracle-query comparison

The primary 12 nontrivial fresh targets recorded **288/288** successful
unknown-fraction randomized Grover trials versus **33/288** iid weighted
classical trials at the quantum trial's realized query budget (phase-oracle
calls plus one explicit verification per measurement). This is a
stopping-time-dependent comparison, not a fixed budget superiority claim.

On a **separate independent** 12-case fixed-budget panel, 24 trials per
case and budget were performed with actual dense coherent simulation:

| Fixed conceptual query budget | Amplification successes | Classical iid successes | Case wins / ties / losses |
|---:|---:|---:|---:|
| 16 | 119/288 | 34/288 | 10/2/0 |
| 64 | 250/288 | 112/288 | 12/0/0 |
| 256 | 288/288 | 188/288 | 8/4/0 |

This demonstrates query efficiency relative to **random iid search** for
these marked-oracle instances, including real losses (169 failures at
budget16; 38 at budget64). It does not beat the stronger structured
classical algorithm.

## Full costs and stronger classical control

The dense phase mask requires enumerating the candidate space up front.
The 12 primary nontrivial cases needed 274,752 exact candidate predicate
evaluations merely to build this mask. Measured summed cost on this host
for one build plus 15 coherent iterations per case: **0.462 s**.
The actual strongest structured route directly solves the target: backward
count-table construction plus one exact marked witness per case totaled
**0.0262 s** on the same panel. Direct lexicographic first-witness enumeration
was faster on some shallow cases. The hindsight per-case minimum of the two
classical methods totaled **0.0123 s**; this is a measured comparator portfolio,
not an oracle-free online router. The reduction's two floating coefficients
occupy 16 bytes, **excluding** the required oracle representation, table,
conditional sampler, and state reconstruction. The DP table can exceed the
dense vector on small instances. These are host observations, not repeatable
hardware quantum speedups; the reversible cost of a physical marking oracle,
state preparation, and diffusion is not modeled.

A supplemental preregistered **meet-in-the-middle exact direct witness**
baseline ([protocol](R36_AMPLIFY_MITM_PROTOCOL.md), [receipt](evidence/r36-amplify/mitm.json))
joined forward prefixes and backward suffixes, verifying every found word.
It reproduced all 15 reachable cases and the one empty case. On the primary
12 nontrivial cases, the hindsight minimum of three classical direct methods
(DP, lexicographic first, meet-in-the-middle) was **0.000808 s** total, versus
0.462 s for the dense oracle build + k=15. No quantum advantage over these
structured classical methods. At the two large scale probes, meet-in-the-middle
took 71.7 ms and 19.0 ms respectively; the DP direct sampler is faster on the
first, while meet-in-the-middle is much faster on the second. The latter
produces a witness but does not calculate the exact marked mass.

### Larger structured-only probes

| Candidate space | Exact marked words | DP states | Estimated Python table payload | Measured table build |
|---:|---:|---:|---:|---:|
| 2,176,782,336 | 12,360,064 | 1,588 | 311,956 B | 4.55 ms |
| 429,981,696 | 198,256 | 66,723 | 13,598,696 B | 341 ms |

The dense simulator **refused** these allocations. A complex128 candidate
vector alone would nominally require 34.83 GB and 6.88 GB respectively,
before masks and temporaries; those are dimensional calculations, not
measured dense allocations. Direct classical conditional sampling produced
verified witnesses, and the two-orbit randomized simulator also verified
one sampled witness for each scale case. The exact count and weighted mass
were cross-checked by separate forward-column DP. The compact structure is
due to the CNOT group and product prior, not an unrestricted exponential
quantum simulation advantage.

## Reproduction and limits

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_amplitude_amplify_r36.py
python benchmarks/r36_amplify.py
python benchmarks/r36_amplify_fixed_budget.py
python benchmarks/verify_r36_amplify.py
python benchmarks/r36_amplify_mitm.py
```

Receipts: [primary](evidence/r36-amplify/receipt.json),
[fixed budget](evidence/r36-amplify/fixed_budget.json),
[independent audit](evidence/r36-amplify/independent_audit.json).
The raw trial records include query counts, schedule and final witness; the
independent audit rechecks successful witnesses and aggregate counts, but
does not reconstruct every rejected sample. The benchmark entry points
regenerate those trials from seeds. Timings are descriptive one-host results.

**Decision:** keep this as opt-in research and a reusable signed geometry
for amplitude-amplifying structured search. For the tested linear program
family, choose direct classical witness construction when its exact table
is available. A useful next test would be a marked predicate with a cheap
reversible circuit but a hard classical counting/witness problem, and
charge the cost of state preparation and every oracle gate. No general
compiler, QEC, hybrid-language-model, or quantum-hardware superiority has
been established.
