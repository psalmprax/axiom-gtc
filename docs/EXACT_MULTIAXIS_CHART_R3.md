# Exact state and measurement coordinate discovery (VQC R3 / ecosystem R5)

This increment preserves the frozen R4 frame, factor, batch and affine
sampling methods. It derives two independent changes of coordinates
from a unitary-state invariant and a commuting-measurement invariant.
No literature was used during this derivation; these are implemented
algorithms, not a priority or novelty claim. A virtual classical
simulation cannot replace arbitrary physical quantum computation.

## Dormant-axis chart

Suppose the current projective state is \(U|\psi\rangle\), expressed in
sparse disjoint frame factors, and a singleton factor q is exactly in
\(|0\rangle\). A T/TDG gate acts through its inverse-frame Hermitian
Pauli \(P=U^\dagger Z_jU\). If P has X or Y on q, write

\[
P=(-1)^s (S_q^kX_qS_q^{-k})\otimes A,
\]

where A is a Hermitian Pauli on all other coordinates and k is zero or
one. The Clifford

\[
V=Z_q^s S_q^k C_q(A)
\]

fixes the complete current state because q is zero, while
\(VX_qV^\dagger=P\). Consequently replacing U by UV and transforming every
inverse Pauli generator by \(V^\dagger(\cdot)V\) turns the physical T into
a one-factor rotation. This is exact even when A overlaps arbitrary
active factors or when P does not commute with earlier rotations. A
selected fresh X direction becomes active; already-active directions
are never presumed separable. If no such dormant axis exists, use the
prior exact bounded factor engine. There is no physical gate-count
reduction claim: this is a simulator representation transformation.

Every selected coordinate emits the physical T wire, dormant axis,
original and controlled Pauli triples, S and Z phase bits, and canonical
SHA256 of inverse tableau before and after the reframe. The
implementation checks that the original P maps to X_q, and commits
the candidate clone only after the actual local rotation succeeds.
Rejected caps cannot change the prior frame, factors or history.

## Multi-axis measurement chart

The displayed inverse physical Z rows can overlap every factor even
when their *commuting span* decomposes locally. Let L be the n-dimensional
span of these rows, a maximal isotropic subspace of the 2n-dimensional
binary symplectic space. For each factor coordinate support F, solve

\[
L_F=\{v\in V_F:\langle v,Z_j^{\rm frame}\rangle_s=0\quad\forall j\}.
\]

Maximal isotropy gives L=L-perp. Each vector of the local nullspace is
therefore in L; recover its original physical generator combination
from its commutation bits against inverse physical X rows, the dual
symplectic basis. Multiply the actual original Pauli rows to bind
the exact sign and verify equality of the X/Z masks and factor support.
Combine all local bases and independently test their parity masks are
linearly independent.

Only when their total rank is exactly n, the complete measurement
factorizes *in this chart*. A physical output label y is mapped to the
local eigenvalue labels by the recovered parity matrix. The probabilities
multiply, because the stored frame state is a product over these
factors. For samples, use each factor's admitted exact affine sampler and
solve the invertible parity system to recover the physical labels. If
the localization rank is incomplete, a candidate chart must not drop
constraints: the previous exact component/batch/sequential route is
retained. A separate bounded row cap precedes the local nullspace
search, and equal per-component budgets bound total local sampling
tables and constraint rows. No Cartesian expansion of the global state
is performed by this admitted measurement chart.

Every admitted factor certificate stores its coordinate support, the
original physical Z combination masks, and exact localized Pauli
triples. Gate steps invalidate any cached localization. A local
sampling cap triggers the old exact sampler, not an approximation.

## Fresh structural challenge

Ten deterministic fixtures were generated after freezing R4, with
seeds 558123+n (hidden-rotation) and 559123+n (hidden-readout). All
observations are exact cyclotomic probabilities. Each matched process
uses max factor support 1024 and aggregate 4096. Old R4 factor-batch
and new multi-axis each execute all gates and 8 queries; hidden-readout
additionally draws 32 samples. Old resource refusal is not a speedup
ratio. Fixture circuit, query, exact analytic expected results, timing
and peak process RSS (Linux KiB) are in the receipt.

| Family | n | R4 | R5 | R5 peak terms | R5 seconds |
|---|---:|---|---|---:|---:|
| hidden rotation | 8 | exact, 256 peak | exact, 1.71x total | 16 | 0.0032 |
| hidden rotation | 16 | factor cap | exact | 32 | 0.0089 |
| hidden rotation | 32 | factor cap | exact | 64 | 0.0256 |
| hidden rotation | 64 | factor cap | exact | 128 | 0.1060 |
| hidden rotation | 128 | factor cap | exact | 256 | 0.4811 |
| hidden readout | 8 | exact | exact, 4.47x total | 16 | 0.0154 |
| hidden readout | 16 | merge cap | exact | 32 | 0.0356 |
| hidden readout | 32 | merge cap | exact | 64 | 0.0563 |
| hidden readout | 64 | merge cap | exact | 128 | 0.1686 |
| hidden readout | 128 | merge cap | exact | 256 | 0.3975 |

The hidden-rotation family uses a dense, seeded CNOT network after
a uniform-magnitude Clifford product input with nontrivial S phases,
then independent physical T/TDG rotations. Its computational basis
distribution is exactly uniform by permutation and phase invariance.
The hidden-readout family uses independent HTH biased inputs then a
dense random CNOT permutation; the exact probability is a product
of \((2+\sqrt2)/4\) and \((2-\sqrt2)/4\) after independently inverting the
bit permutation, not inferred from simulator output. At 128 wires,
measured R5 process RSS was 18688 KiB and 20732 KiB respectively, runtime
overhead included.

Both actual CLI examples were executed with 8 probabilities, one
Pauli expectation and 32 samples, norm 1, active 256 terms, localized
rank 128. Random mixed circuits and explicit controlled-P permutation
phase checks, cache mutation, incomplete localization, cap fallback
and atomic T rejection are tested. The separate independent blind
comparison additionally covers generic small mixed circuits and a fresh
large parity-phase challenge; see independent ecosystem receipts, not an
assumption of universal speed advantage.

## Reproduction

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_exact_multiaxis_chart.py -v
PYTHONPATH=src python scripts/benchmark_multiaxis_chart.py
PYTHONPATH=src python -m axiom_gtc.exact_multiaxis_cli examples/exact_frame/multiaxis-hidden-rotation-128.json
PYTHONPATH=src python -m axiom_gtc.exact_multiaxis_cli examples/exact_frame/multiaxis-hidden-readout-128.json
```

The optional backends are dormant and multiaxis; the latter includes
both transformations. Public fields match previous exact probability,
Hermitian Pauli and seeded sample semantics, plus algebra certificates.
Absolute complex amplitudes/global phase are not represented. Claimed
improvements are limited to admitted workloads; saturated non-Clifford
directions, unresolved connected measurement algebras and high-rank
entanglement may still require exponential resources. No actual
photonic devices, multi-level hardware, or physical quantum advantage
are demonstrated.
