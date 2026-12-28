# R36: coherent quantum walks on structured search/constraint graphs

Base `d6e0701739f656cbf6621bc8d2aef46f31ce4aa4`. Opt-in research route. No stage/default model changes, quantum hardware runs, or universal search advantage. The fixed panel, schedules and controls were stored before measuring outcomes in [protocol.json](evidence/r36_walk/protocol.json).

## Genuine coherent operation and certificate

Consider the n-bit hypercube and a normalized direction register of dimension n. State |x,d> is a directed arc from vertex x to x XOR 2^d. The unitary step is `S C_m`, with controlled reversible shift `S`, Grover coin `C=2|s><s|-I`, `|s>=sum_d |d>/sqrt(n)`, and marked coin `C_m=-I` at marked vertices, `C` otherwise. Start uniformly over all arcs with complex amplitudes. Measurement success sums squared moduli of all amplitudes with marked data vertices. This is a true unitary coined quantum walk, not a stochastic graph traversal.

The supported oracle depends only on Hamming weights in known contiguous blocks after a known XOR orientation. Define cell `w=(w_1,...,w_k)`, size `D_w=∏ binom(g_i,w_i)`. An orbit-arc label `(w,j,b)` describes a direction in block j whose oriented source bit is b. Its exact multiplicity is `D_w m_(j,b)` with `m_(j,0)=g_j-w_j`, `m_(j,1)=w_j`. The normalized uniform sum over those arcs defines an orthonormal quotient basis. For all unmarked cells, the coin matrix entry between direction-types is exactly `2 sqrt(m_a m_b)/n - δ_ab`; at marked cells it is negative identity. Therefore the coin preserves the orbit-uniform amplitude subspace. The shift maps `(w,j,b)` to `(w+(1-2b)e_j,j,1-b)` with exactly equal integer multiplicity (binomial identity), and is involutive. The constructor checks total arc count n2^n, per-cell direction count n, marked arc count nM, multiplicity equality and shift involutivity; these establish invariant orbit structure. Initial coefficient is `sqrt(D_w m/(n 2^n))`. Numerical amplitude evolution is complex128; exact certificate refers to structural counts, not arbitrary floating-point equality. Dense opaque masks can be admitted only after complete bounded membership invariance validation; a deliberate one-vertex corruption within a cell is rejected. Wide quotient input must be explicitly structured; it is not an oracle-inference algorithm.

A separate independent gate-algebra check embeds the direction register in ceil(log2 n) qubits. An explicit uniform-direction Householder matrix U maps coin |0> to |s>, leaves invalid padded directions decoupled, and yields this circuit sequence: U†; controlled marked phase on coin zero; coin-zero reflection; U; coin-controlled data bit X. The marked operation is exactly `C(I-2|marked><marked|⊗|s><s|)`. The comparator emulates reversible binary Hamming counters across source bits, marks equal weight tuples, then reverses every increment and verifies clean counters. No claim is made for native gate optimality; for a non-power-of-two coin, preparation is not decomposed into hardware gates.

## Fixed fresh benchmark, negative controls and strong baselines

All 11 cases retain both favorable and unfavorable evidence. The fixed schedule is rounded `π/(2√2)√(N/M)` (or 24 steps for the no-solution control); a separate diagnostic peak over the predetermined horizon is reported but not used to select the algorithm. Dense simulation performed full complex amplitude checks through the entire fixed horizon on eight cases, up to 14 data bits; maximum micro-amplitude difference `1.083e-15`. Every checked case's probability and norm also agreed within `1e-10`. All eight dense trajectories independently sampled 128 measured vertices at the fixed step, and all 11 quotient routes sampled 128 micro-vertices, each tested against the original explicit predicate. No-solution case returned zero marked samples and probability zero. The squared-amplitude incoherent walk, tested independently on dense graphs for the initial four steps, remains uniform at success M/N, even on cases where the coherent walk amplifies it. Thus the results depend on interference, not renamed random-walk behavior. Additional arbitrary complex initial states and invalid-coin leakage are covered by tests. A logical oracle resource census independently checks 33,623 reversible membership evaluations and 25 padded gate-algebra steps (maximum error `1.25e-16`, zero invalid-coin amplitudes).

| Fixed case | Marks M | Walk steps | Success | Walk queries + verification / expected hit | Grover same metric | Random-order classical membership calls | Informed classical backtracking nodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| single-6 | 1 | 9 | 0.41177 | 24.29 | 7.02 | 32.5 | 7 |
| single-10 | 1 | 36 | 0.43343 | 85.37 | 26.01 | 512.5 | 11 |
| single-14 | 1 | 142 | 0.45532 | 314.06 | 101.00 | 8192.5 | 15 |
| two-separated-10 | 2 | 25 | 0.40150 | 64.76 | 18.01 | 341.67 | 11 |
| two-antipodal-12 | 2 | 50 | 0.44662 | 114.19 | 36.00 | 1365.67 | 13 |
| balanced-10 | 100 | 4 | 0.21841 | 22.89 | 3.00 | 10.15 | 16 |
| heterogeneous-13 | 450 | 5 | 0.33356 | 17.99 | 4.03 | 18.17 | 21 |
| no-solution-8 | 0 | 24 | 0 | undefined | undefined | no successful hit | 1 |
| single-20 | 1 | 1137 | 0.47077 | 2417.31 | 805.00 | 524288.5 | 21 |
| single-28 | 1 | 18198 | 0.48018 | 37900.56 | 12868.00 | 134217728.5 | 29 |
| constraint-64 | 94,773,778,800,340,640 | 15 | 0.30582 | 52.32 | 11.05 | 194.64 | 99 |

Oracle-only expected values use repeat-until-success `(steps+1)/p`, including ideal coherent phase query and final membership verification. The walk uses one **controlled** phase-oracle invocation per step, and an implementation from a reversible bit membership function can require two evaluations for compute/uncompute. Classical random-order expectation `(N+1)/(M+1)` assumes a random permutation and no repeat, and Grover is an independent closed-form comparator under the same phase-query abstraction. The square-root schedule assumes known M; the no-solution test is not a robust general quantum nonexistence certificate. Dense simulation actually evaluates all N classical membership bits to initialize its marked table; that cost is explicitly counted separately in the receipt. The quotient uses known anchor and marked orbit labels. It cannot be used to infer opaque hidden marks or claim classical wall-clock advantage for unstructured oracle search.

In the ideal oracle model, walk beats random-order classical search on nine of ten solvable cases, loses on balanced-10, and is weaker than Grover on **all ten**. The informed classical solver uses the same explicit block structure as the quotient, checks partial assignment feasibility from permitted weight cells, returns an independently checked vertex and often visits only O(n) nodes. It is the relevant stronger known-structure baseline; unlike opaque oracle calls, its node count and cell feasibility checks are not equivalent to quantum queries. Thus the result is useful as a simulation compiler for coherent walk dynamics, not a reason to use the walk for these easy explicit constraints.

## Computation, memory, and oracle implementation cost

Single-14 full dense dimension 229,376 complex amplitudes; quotient dimension 28 (8,192x state-size reduction), 3,670,016 vs 448 complex128 bytes. Paired simulator-step timing on this host was 83x (first pre-final repetition 73x; not a native optimized baseline, and hardware speed is not asserted). A separate eight-step profile including Python object overhead and NumPy tracemalloc buffers measured 13,063,686 dense vs 13,532 orbit stepping peak bytes, not total process RSS. All dense cases record separate setup and paired step elapsed times; no strong external tensor-network or specialized walk simulator is claimed to be beaten.

The 64-data-bit structured test has 60,800 quotient amplitudes (972,800 state bytes), and the actual Python-traced stepping peak was 17,312,604 bytes including metadata. Its full directed-arc dimension is `64*2^64`, not physically simulated; the formal dimension ratio is ~1.94e16. This large comparison is exact combinatorial accounting plus the proven symmetry certificate, **not** a dense 64-bit numerical verification or arbitrary 64-qubit capacity. On the fixed 15-step walk, success rises from ~0.00514 initial to 0.30582. This test's explicit reversible oracle requires 15 clean counter ancillas, six coin qubits, 64 data qubits = 85 logical qubits before any gate-decomposition ancillas. Per controlled phase query it uses 640 logical controlled-X increments/uncomputes across control arities one through five, 64 orientation X gates and two equality phases on 21 bits. Per step also 64 six-controlled-X shifts and two six-Hadamard uniform-coin preparation calls plus a coin reflection. These are counts of a multi-controlled logical gate library, not fault-tolerant T-depth, hardware qubits or energy/cost metrics. Grover's phase uses the same counters but without coin controls; its vertex diffusion has an n-bit reflection. The cost census is exposed so ideal query counts are not mistaken for executable physical costs.

## Reproduction

```sh
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/benchmark_r36_walk.py --out /tmp/walk.json
python scripts/verify_r36_walk_oracle.py --out /tmp/walk-oracle.json
python scripts/profile_r36_walk.py --out /tmp/walk-memory.json
python -m pytest -q tests/test_r36_walk.py
```

[Main benchmark receipt](evidence/r36_walk/receipt.json), [logical oracle and padded-register receipt](evidence/r36_walk/oracle-receipt.json), [allocation profile](evidence/r36_walk/memory-profile.json), and [focused tests](evidence/r36_walk/local-tests.txt) preserve exact scopes and negative results. Eleven focused tests passed. Generic non-orbit-invariant constraints, arbitrary graph quantum backtracking, dynamic graph discovery, circuit-level noise/fault tolerance, native gate decomposition and physical quantum advantage remain open.
