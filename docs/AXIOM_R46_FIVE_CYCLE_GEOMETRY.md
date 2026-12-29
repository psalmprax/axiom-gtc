# R46 — five-cycle geometry and bounded exact contractions

## Scope

Research direction 5 of the seven paper-driven experiments. This is an isolated opt-in utility, not a change to the incumbent quantum compiler, QEC or default simulator. Source: Emile Anand, [The Asymptotic Rank of the Five-Cycle Tensor](https://arxiv.org/abs/2611.36285v1), particularly Theorems 1.1–1.3, Proposition 6.3, Sections 6.1 and 7. The asymptotic rank claims are conditional on this preprint and its referenced curvature and rectangular-multiplication theorems; we did not independently verify their full proofs or formalization. No finite optimal separated decomposition, arbitrary-circuit lower bound or quantum gate savings follow from this module.

## Exact geometry diagnostic

For five labelled metric points, compute cyclic side sum `S`, diagonal sum `L`, and `r_i`, the distances from the vertex opposite each longest cyclic side. Test `3*S-L-r_i >= 0` exactly. Separately test `J-2P` for positive semidefiniteness by all principal minors, using exact rational elimination. PSD suffices for copositivity but is not necessary. Passing these diagnostics does not certify a CAT(0) embedding or an actual spectral price.

Two exact controls demonstrate the value of the added geometry test:

| Price matrix | Pseudometric | PSD | Selection condition | L |
|---|---|---|---|---:|
| Repeated planar labels A,A,B,B,C (Paper §4) | pass | pass | pass, equality | 49/12 |
| Symmetric cycle metric: side 5/12, diagonal 5/6 | pass | pass | **fail**, slack -5/12 | 25/6 |

The second candidate was admissible under triangle and PSD tests alone, yet cannot satisfy the paper's CAT(0) necessary condition. The stricter upper exponent drops from 25/6 to 49/12, a difference of 1/12.

## Conditional asymptotic and finite rank diagnostics

Let `p = prod(q)` and `m = min(q)` for five positive bond dimensions. The module represents bounds on the **twelfth power** of asymptotic rank without floating-point exponentiation:

- lower = `max(m**49,(p//m)**12)`;
- upper = `Fraction(p**12,m**11)`.

The ordinary max-cut flattening rank `p//m` is unconditional; the finite separated-rank lower ceiling derived from the asymptotic theorem is conditional. The finite upper is the naive separated expansion `p`, not the asymptotic upper. For binary uniform bonds, this gives a conditional finite lower of 17 and a naive upper of 32, not an exact finite rank. Uniform bonds give equal asymptotic bounds; a unit bond degeneracy also gives equality. An independent exhaustive max-cut calculation checks the flattening lower on 1,024 small bond tuples.

## Finite exact route and fair benchmark

The new planner independently enumerates 60 cyclic adjacent-pair merge sequences (5*4*3) for `trace(A0 A1 A2 A3 A4)` and scores classical scalar multiplications, additions and peak logical intermediate element count. A directed replay verifies the plan's cost and adjacency before execution. The final two adjacent factors are evaluated by a double-axis inner product instead of forming a full square matrix. Peak elements exclude caller-owned input arrays and backend scratch. Integer execution conservatively rejects possible int64 overflow; complex and general float arithmetic are not proved exact. This planner does **not** implement the paper's rank decomposition. Its success is limited to connected adjacent pairwise contractions; no disjoint outer product, slicing or fast matrix multiplication in search space.

Validation: `PYTHONPATH=src python -m pytest -q tests/test_five_cycle_geometry_r46.py` passed six tests. It checks 243 bond tuples against independent explicit scalar summation, a matrix-chain recurrence and NumPy multi_dot, existing GTC exact Tensor/contract references on three fixtures, all cut bounds, exact rational metric controls, rank arithmetic, plan tampering, malformed dimensions, overflow, complex non-conjugate semantics and memory-cap rejection.

Benchmark: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/five_cycle_geometry_r46.py --output benchmarks/results/five_cycle_geometry_r46.json`. Fixed seeds; 11 dimension cases, 31 interleaved timing repeats, each integer-valued float64 fixture lies within an exact integer range; all routes agreed exactly. Four baselines include actual optimized native contraction, not only naive loops.

| Comparison | Candidate arithmetic wins/ties/losses (11) | Aggregate multiplications | Median baseline/candidate execution time ratio |
|---|---|---:|---:|
| Certified candidate | — | 7,062,763 | 1.00 |
| NumPy optimal preplanned einsum | 0 / 11 / 0 | 7,062,763 | 1.40 |
| NumPy multi_dot, best cyclic cut | 10 / 1 / 0 | 9,197,365 | 0.55 |
| NumPy fixed chain | 11 / 0 / 0 | 16,600,576 | 0.30 |

The checked route was faster than preplanned NumPy einsum on this panel but lost all eleven against the best-rotation multi_dot timing, despite lower arithmetic count. Hence no default performance promotion. Timings are local, not CI or accelerator results. Planning and execution are recorded separately. On `(2,2,3,13,7)` the planner trades 276 multiplies and 32 peak logical elements for 331 multiplies and 27 elements; at 26 it rejects. Uniform dimensions use `3*n^3+n^2` multiplications, showing why a separated-rank exponent around 4.08 is not a lower bound on unrestricted trace computation.

## Admission and next research

Keep R39 and existing simulator routes unchanged. Use the geometry diagnostic to prune impossible spectral-price candidates, and the planner only when an explicit bounded five-factor trace is identified and its resource limits matter. A constructive separated decomposition, integration into arbitrary circuit graphs, independently checked proof dependencies, full native/accelerator testing and robust cross-backend performance all remain open. No claim of a physical breakthrough, general simulator advantage, or quantum gate count reduction.
