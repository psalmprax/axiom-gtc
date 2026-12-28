# R36: actual QSP/QSVT phases, directional singular geometry

## Scope and reproducibility

This is an opt-in CPU research simulator of **actual phased unitary
circuits**, not a classical polynomial proxy labeled quantum. It is not
a physical quantum computer, a new general QSVT theorem, a quantum
speedup demonstration, or an end-to-end language-model improvement.
Conventional rectangular QSVT already exploits singular spaces; the
directional optimization below is a specialized implementation improvement
over AXIOM's explicit signed-dilation chart.

All four protocols were separately committed before their corresponding
experiments. They preserve the original R34/R35 baselines.

| Evidence | Exact local measured source commit |
|---|---|
| QSP phase and matrix panel | `3ef44f590bb3fce9425882ad2171bd38831612f8` |
| Signed chart primitive gate panel | `d792f4899888271c8d112ab8e6567a0e6bc3cc0d` |
| Directional primitive gate panel | `2d120db2e48e7437401323f57e26cbfee2b424cc` |
| Exact rational polynomial proof | `d66befc2b995ec631b50b4aac8d764e8fade411c` |

Exact source digests, protocol digests, runtime and result rows are in
`benchmarks/r36_qsvt/{receipt,gate_receipt,directional_receipt,rational_receipt}.json`.
Source commit IDs refer to the local research history; the per-file SHA-256
digests permit byte-wise identification if a consolidating repository uses
different commit IDs. No historical receipt is modified.

## 1. Mathematical construction

For x in [-1,1], define

```
W(x) = [ x              i sqrt(1-x²) ]
       [ i sqrt(1-x²)   x             ]
Z(φ) = diag(exp(iφ), exp(-iφ))
Uφ(x) = Z(φ0) W(x) Z(φ1) ... W(x) Z(φd)
```

The target real polynomial is the real part of Uφ(x)[0,0]. A coherent
branch qubit Hadamard, branch-controlled Uφ/Uφ*, and another Hadamard,
then projecting branch and signal ancillas onto zero, obtains precisely
that real part. Omitting the branch does **not** implement the real
polynomial. This is numerically tested through actual full unitary
products, not inferred from scalar values.

For a real matrix A normalized by its largest singular value, Hermitian
dilation H=[[0,A],[Aᵀ,0]] supplies a real-symmetric signal.
The explicit W(H) replaces sqrt(1-x²) by the matrix square root
sqrt(I-H²). In this implementation the square root is constructed by
dense eigendecomposition. Its computational and physical gate-loading
costs are not free.

The fixed target is a regularized ridge filter:
f(x)=1.6 sqrt(0.1) x/(x²+0.1). All degrees use the same normalized target.
The odd polynomial p(H) transfers a left input to the right singular
space. For A=U diag(s) Vᵀ it gives V p(s) Uᵀ. This is the scaled
regularized inverse direction, not unrestricted inversion.

## 2. Phase synthesis and strong comparisons

| Degree | Maximum scalar phase/polynomial difference | Max target error, grid | Target < 0.003 |
|---:|---:|---:|---|
| 7 | 7.44e-15 | 0.116253 | No |
| 11 | 1.56e-15 | 0.034718 | No |
| 15 | 1.67e-15 | 0.010174 | No |
| 19 | 1.89e-15 | 0.00295828 | Yes |

All phases synthesized on the first deterministic restart, six optimizer
function evaluations per degree; all four sequences are retained. The
independent polynomial coefficient recurrence disagrees in l1 norm by
at most 3.44e-10; direct gate products have maximum scalar discrepancy
7.44e-15. All **16** matrix cases (four degrees × four fixtures) passed
explicit coherent unitary, identical-degree Chebyshev recurrence,
singular chart, and direct SVD/normal-equations checks. Maximum
coherent-vs-same-polynomial absolute error is 8.21e-15. Maximum full
coherent-matrix unitarity deviation is 4.27e-14.

The four fixtures include rank-4 structured 64×64, unstructured
16×16, and two real archived R33 8×32 projection weights from
independently trained adaptive-entangled checkpoints. Inputs use eight
actual token embedding vectors transformed by the normalized projection;
this is a bounded reconstruction/filtering task, not new model training
or prediction evaluation.

At degree 19:

| Fixture | Max output L2 error vs exact ridge | Mean selected probability | Full / signed / directional total wires |
|---|---:|---:|---|
| Synthetic rank-4 64×64 | 0.000876 | 0.01644 | 9 / 5 / 4 |
| Dense 16×16 | 0.001963 | 0.40016 | 7 / 7 / 6 |
| Actual checkpoint A | 0.000891 | 0.30439 | 8 / 6 / 5 |
| Actual checkpoint B | 0.000858 | 0.33942 | 8 / 6 / 5 |

The padded wire counts include both ancillas. The lower-dimensional
directional chart produces only the selected left-to-right block,
not the whole original dilation unitary. Initial classical projection
probability of rank-4 structured inputs into the retained chart is
0.06981, versus approximately one on the full-rank checkpoint inputs.
Those probabilities and postselection overhead must be counted.

Classical precomputed SVD is faster than applying the simulated QSP
phase chart in every recorded CPU comparison; the same-degree
Chebyshev recurrence requires no spectral square-root construction.
No time advantage is claimed against these stronger controls.
Dense block setup is O(N³) and explicit oracle storage O(N²); thin
SVD/isometry preprocessing also costs classical time. Reported gate
counts below exclude arbitrary original-basis isometries, data
loading, connectivity routing and physical fault tolerance.

## 3. Genuine chart primitive gates and geometric directional reduction

Synthesize the diagonal chart signal oracle by uniformly controlled
Rz rotations and Hadamards (W(x)=Rx(-2 acos(x))). The cyclic Gray
sequence and Walsh inverse produce an actual H/Rz/CNOT gate list.
Each branch-conjugated phase uses target CNOT conjugation. Independent
matrix simulation applies all individual 1- and 2-qubit gates and
checks the entire signed-chart operator.

The sign identity W(-s)=-W(s)* permits removing sign-dependent angles,
XOR-conjugating via sign and branch controls, and adding Z(sign) for the
relative phase. **This tied** the stronger zero-rotation-eliminated
and CNOT-canceled baseline on all 16 cases (the different gate type
is not a physical advantage). Removing the sign Z is a rejected control.

A genuinely reduced directional representation follows because
p(-s)=-p(s) for odd degree. In the signed eigenbasis the selected
left-to-right block is [p(s)-p(-s)]/2=p(s). Thus the positive mode register
alone suffices for this selected output. Unlike the full signed matrix
route, it does not allocate the sign wire or compute irrelevant sign
sectors. The direction-specific route refuses even degree.

| Degree 19 actual circuit | Signed chart CNOT | Directional CNOT | Reduction |
|---|---:|---:|---:|
| Synthetic rank-4 64×64 | 192 | 154 | 19.79% |
| Dense 16×16 | 420 | 382 | 9.05% |
| Actual checkpoint A | 268 | 230 | 14.18% |
| Actual checkpoint B | 268 | 230 | 14.18% |

All 16 directional circuit and actual RHS comparisons passed, reducing
aggregate explicit CNOT count 3,152→2,736 (13.20%) and total wires by
one relative to the signed chart. Maximum full signed baseline gate
matrix difference is 1.10e-14, directional reconstructed RHS error
4.28e-15. This is a declared **directional block** optimization, not
an assertion of better universal quantum circuits or full-unitary
equivalence.

## 4. Exact rational uniform proof for degree 19

Unlike a sampled target-error result, the retained degree-19 binary64
coefficient polynomial has a rigorous bound on the entire real interval.

With a=sqrt(1/10), b=sqrt(11/10), t=b-a and alpha=(8/5)a, expanding the
two simple poles ±ia via the Chebyshev geometric series gives odd
coefficients c_k=K(-1)^((k-1)/2)t^k for K=2alpha/b and even coefficients
zero. Adjacent rational root bounds with denominator 10^40 are
verified by exact squaring. This permits rational bounds on every
analytic coefficient.

For each of 32,769 dyadic x=m/32768 on [0,1], evaluate the actual
binary64-coefficient polynomial **exactly** via integer recurrence
T_k(m/D)=n_k/D^k, n_(k+1)=2m n_k-D² n_(k-1). Compare against both
exact rational endpoint bounds on the target. Odd parity supplies the
negative half interval. All grid errors are ≤37/12500 = 0.00296.

Since |T_k'|≤k², a differentiated geometric-series tail bounds the
inter-grid derivative error:
K t^21 [21²/(1-t²) + 84t²/(1-t²)²
+4t²(1+t²)/(1-t²)³], plus the exact weighted discrepancy between the
stored and analytic coefficients. Thus the global bound is
grid bound + derivative bound/(2D).

**Proved uniform maximum approximation error ≤ 0.0029855449326629093,
strictly below the frozen 0.003 threshold.** This is an exact rational
certificate for the retained polynomial target, not a formal interval
certificate for trigonometric phase gates; their realization has the
separate numerical unitary validation above. Perturbed coefficient,
wrong parity and wrong degree controls all rejected.

## 5. Reproduction

NumPy and SciPy (for optional synthesis) are required. The actual
environment used NumPy 2.3.5 and SciPy 1.17.0, single-thread BLAS/OMP.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python -m unittest discover -s tests -p 'test_r36_qsvt*.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_r36_qsvt.py --out /tmp/unique-qsvt-phase.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_r36_qsvt_gates.py --out /tmp/unique-qsvt-gates.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts \
  python scripts/benchmark_r36_qsvt_directional.py --out /tmp/unique-qsvt-directional.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_r36_qsvt_rational.py --out /tmp/unique-qsvt-rational.json
```

13 focused tests passed. The subsequent gate and rational replay
scripts read the retained phase receipt, and all replay outputs refuse
overwrite. Negative controls cover invalid shapes, parity, norms,
nonzero discarded singular subspaces, phase tampering, omitted
coherent branch, omitted sign phases and invalid direction.

**Limitations:** real block encoding only, degree≤63 phase model,
odd-degree numerical synthesizer, dense eigensqrt oracle, bounded
gate simulator, and no mapped hardware compilation of full matrix
isometries. More general phase targets, complex/non-Hermitian signals,
fault tolerance, end-to-end model validation and comparisons with
hardware-native QSVT implementations remain future work.
