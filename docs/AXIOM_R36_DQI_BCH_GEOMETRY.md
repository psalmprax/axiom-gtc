# R36 DQI — coherent binary optimization and certified two-error decoder geometry

## Scope and reproducibility

This independent track is based on GitHub review branch commit `d6e0701739f656cbf6621bc8d2aef46f31ce4aa4`. The 12 randomized instance seeds, degrees, decoder comparisons, acceptance criteria and negative controls were committed before execution in local commit `677a30a`. All results, including the classical baseline wins and collision failure, are kept. No prior QEC, compiler, competition or LLM benchmark is modified. This is bounded exact simulation and logical reversible-gate accounting, **not measured quantum hardware, a competition submission, or generic quantum advantage**.

The algorithm is the binary max-XORSAT specialization of [Optimization by Decoded Quantum Interferometry](https://arxiv.org/abs/2408.08292) ([published Nature article](https://www.nature.com/articles/s41586-025-09527-5)), not a renamed classical decoder. It constructs a coherent weighted shell state on an error register, phases it according to the clause right-hand sides, computes a syndrome into another register, coherently erases the error via a reversible syndrome-decoder XOR, and Hadamard-transforms the syndrome into assignment amplitudes. We implement this with explicit register labels (sparse exact basis amplitudes) and literal dense gates in the smallest case. For a degree-two fixture, define

\[
f(x)=\sum_{i=1}^{m}(-1)^{v_i+b_i\cdot x},\quad
\left|\psi_0\right\rangle=\sum_{k=0}^2 \frac{w_k}{\sqrt{\binom{m}{k}}}\sum_{|y|=k}|y\rangle|0\rangle.
\]

The fixed nonnegative weights are obtained from the largest-eigenvalue vector of the symmetric three-by-three shell adjacency matrix with neighboring off-diagonals \(\sqrt{(k+1)(m-k)}\). Apply phase \((-1)^{v\cdot y}\), then compute \(s=B^Ty\), then \(y\mapsto y\oplus D(s)\). Zero residual is explicitly postselected, not assumed; the final \(H^{\otimes n}\) on the syndrome register yields coherent interference. An independent objective-domain polynomial oracle evaluates Krawtchouk sums, and a separate explicit GF(2) matrix objective enumerates all assignments. No objective oracle or classical optimum is supplied to the DQI circuit.

## Certified field geometry decoder

Use nonzero elements \(a\in\mathrm{GF}(2^r)\) and columns \(b_a=(a,a^3)\). These are standard two-error BCH-style syndrome coordinates; the contribution here is a specific bounded logical reversible realization and its measured verification, not a new coding theorem. For two distinct nonzero error locations \(a,b\), write \(s=a+b\), \(t=a^3+b^3\), so \(s\ne0\). For a candidate location \(a\),

\[
t+s^3=a^2s+as^2.
\]

For fixed nonzero \(s\) the right-hand side is a quadratic in \(a\), so there are at most two roots. A root pairs with \(a+s\); if one root is zero, the other represents a single error. Zero syndrome maps to the empty support; an invalid syndrome has no matching nonzero locations. Therefore the weight-≤2 map is injective on the tested fields. Exact finite field arithmetic is checked by nonzero multiplication permutations. The decoder updates all error-mask bits reversibly without reading the objective: compute \(t\mapsto t+s^3\) with quadratic ANF; compute a single nonzero-\(s\) flag; check each \(a\) using a linear XOR map on the shared transformed syndrome and an equality-controlled X on the corresponding error bit; restore the linear map, flag, and cube. Since the map is linear in \(a\) over binary field coordinates (squaring is GF(2)-linear), Gray order reuses the XOR transitions. We independently enumerate the syndrome dictionary and exhaustively compare the circuit's XOR action including dirty/nonzero target registers and scratch restoration for every syndrome. The actual modeled primitive ladder (X/CX/CCX only, with negative controls explicitly conjugated) is executed on all 5,440 syndrome inputs across these four geometries.

| Field r | Constraints m | Syndrome qubits n | Distinct supports ≤2 | Direct equality dictionary CCX | Field circuit CCX | Decoder width (dictionary → field) |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 7 | 6 | 29 | 441 | 49 | 17 → 16 |
| 4 | 15 | 8 | 121 | 2,925 | 143 | 29 → 27 |
| 5 | 31 | 10 | 497 | 16,337 | 341 | 49 → 46 |
| 6 | 63 | 12 | 2,017 | 83,349 | 797 | 85 → 81 |

All rows use the same clean-ladder decomposition convention: a k-control X (k≥2) is counted as 2k−3 CCX using k−2 reusable clean scratch. The field width additionally includes its one nonzero flag. At r=6 this is 99.04% fewer modeled CCX and four fewer decoder-register qubits than the direct dictionary, with 830 additional CNOT and 782 X in the explicitly decomposed **field** decoder, 2,409 primitive gates total. The naive shared-minterm dictionary actually costs 84,672 CCX at r=6; an exploratory exact canonical Boolean ANF baseline costs 1,229,606 CCX. These baselines are unoptimized general-purpose table/oracle realizations, not the strongest possible BCH arithmetic circuit. The exploratory natural-binary traversal of the same field circuit costs 938 CNOT versus Gray's 830; both have the same CCX cost. No physical native connectivity, T-count, hardware depth, or optimal reversible decoder lower bound is claimed.

## Coherent quantum state and classical controls

All 12 frozen RHS seeds had postselection probability 1 (up to floating roundoff). Sparse DQI and independently evaluated Krawtchouk amplitudes agree to maximum absolute error 5.56e−17. All three 7-constraint cases were additionally simulated on every basis state of the complete 14-wire error/syndrome/flag circuit, including actual prefix-controlled RY preparation, phase encoding, all syndrome CNOTs, reversible multi-control decoder, and H transform: maximum amplitude error 8.33e−17. The optional independent Qiskit 2.6.3 replay uses the full explicit decomposed decoder with its scratch, 16 qubits/65,536 amplitudes. All three complete circuits agree to maximum complex amplitude error 1.00e−14; leaked probability into nonzero residual or scratch is ≤6.14e−31. The Qiskit controlled RY operations are not decomposed into hardware native gates.

| m | DQI expected satisfied (range) | Uniform or fully dephased expected | Exact classical optimum (range) | DQI optimum probability / uniform (range) |
|---:|---:|---:|---:|---:|
| 7 | 5.6794 | 3.5 | 6 | 8.23× |
| 15 | 9.9415–10.8717 | 7.5 | 12–13 | 15.20–28.91× |
| 31 | 20.1208–20.2910 | 15.5 | 23–25 | 24.01–52.12× |
| 63 | 38.3119–38.4138 | 31.5 | 44–46 | 39.68–65.00× |

- Across 49,152 draws per sampler, the coherent DQI sampler returned 17,592 optimal assignments, versus 1,707 for uniform. This shows concentration of probability, not a runtime or hardware result. Best-of-4,096 sampling reaches the exact optimum in 12/12 instances **for both samplers**, because the assignment domain is at most 4,096. A fixed 32-restart single-bit classical greedy optimizer reaches optimum 10/12. Its two failures are retained; it uses different and explicitly recorded work, so it is not an equal-cost speed comparison. Exact vectorized exhaustive optimization reaches optimum 12/12. On this host the total measured sparse simulation cost is much greater than exact classical enumeration; the measured timings are descriptive and not isolated hardware benchmarking.
- Fully dephasing the syndrome before H gives a uniform assignment distribution, since each definite Fourier basis state has flat magnitude. Coherent signs, not a classical selection of low-weight errors, produce the observed enrichment.
- Deliberate collision fixture columns `(1,1,2)` has three colliding supports, two residual sectors and only 9/14 (64.286%) accepted probability. Dense direct circuit agrees with the explicit residual-aware sparse process to 9.72e−17, whereas assuming clean polynomial amplitudes gives error 0.5483. This falsifies silent decoder erasure when support is not injective. No failure shots are discarded in claiming the acceptance probability.

The largest sparse experiment models 63 error qubits and 12 syndrome qubits; it stores only 2,017 nonzero shell basis terms, then 4,096 syndrome amplitudes. This is a structure-aware classical simulation, not an arbitrary 75-qubit statevector. Explicit reference state preparation uses 2,016 prefix-controlled RY at m=63 (maximum 62 controls), plus RHS Z, syndrome CX, and final H gates recorded separately. No complete native synthesis or lower bound for these multi-controlled rotations is presented. A more efficient standard Dicke preparation, more general error degree, noisy/postselected preparation, and matched optimized classical solvers at materially larger problem sizes are needed before attributing an end-to-end advantage to DQI. The 900-qubit competition decoder solves a different large finite-field circuit and is **not modified or compressed** by this experiment. Transfer requires independently identifying these algebraic structures in the actual competition circuit and certifying the entire replacement.

## Reproduction

Run from repository root with NumPy installed:

```sh
PYTHONPATH=src python scripts/benchmark_r36_dqi.py --dir docs/evidence/r36-dqi
PYTHONPATH=src python -m unittest discover -s tests -p test_r36_dqi.py -v
# Optional independent simulator; the version pinned in existing R20 requirements was used:
PYTHONPATH=src python scripts/audit_r36_dqi_qiskit.py --dir docs/evidence/r36-dqi
```

The frozen manifest, per-instance benchmark, independent Qiskit audit and seven focused test outcomes are in `docs/evidence/r36-dqi/`. Full benchmark results include oracle-call counts, probabilities by draw budget, complete logical control counts, exact amplitude residuals, and classical timing. These measurements do not promote a new default decoder or change prior scoring policy.
