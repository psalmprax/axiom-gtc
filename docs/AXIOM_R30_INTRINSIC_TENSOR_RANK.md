# AXIOM R30 — Intrinsic tensor rank and certified wide phase synthesis

R29 remains the frozen general compiler/observable benchmark (strict unchanged rubric **9.340278/10**). R30 is a new exact specialized phase-grammar result and a verified compiler extension, not a new general performance rating. R29 topology, noise, QEC and old portfolio remain available. **No integration or retraining of the hybrid quantum LLM is claimed.**

## 1. Strongest new result

Recover the intrinsic algebraic structure of an obfuscated, connected phase polynomial instead of attempting a coset search in all physical coordinates. Six-bit physical-coordinate restriction from R29 is replaced by six-bit **intrinsic dimension** on one exact path, and a separate polynomial rank-tight recovery path up to rank 128. A bounded rank-plus-one route and optional exhaustive rank-plus-two obstruction extend this further.

Fresh, fixed-seed panel: 18 wide connected phase circuits, including random intrinsic phase laws, planted hidden identities in random dense coordinates, terminal affine coupling, physical even-phase residuals and two intentionally non-rank-tight controls. The planted generators are not supplied to the solver. Of these, **16 exact minima certified** under the default budget (6 rank-tight, 5 intrinsic coset, 5 rank-plus-one); two controls refused an optimum. An explicit stronger obstruction search later resolves one of the controls (see §3); the other remains refused. These are minima over arbitrary parity masks on the given physical register in the modulo-8 phase-polynomial grammar. No claim of unrestricted Clifford+T global optimality, arbitrary quantum state simulation, or universal advantage.

| Selected structured fixture (separate objective winners) | Prior available T | R30 T | Prior available CX | R30 CX | Prior available depth | R30 depth |
|---|---:|---:|---:|---:|---:|---:|
| 64-wire, random rank-6 law | 33 | **10** | 1587 | **397** | 1582 | **126** |
| 64-wire, hidden rank 24 | 744 | **24** | 16361 | **1527** | 16963 | **563** |
| 128-wire, random rank-6 law | 32 | **12** | 3328 | **714** | 3212 | **139** |
| 128-wire, hidden rank 32 | 752 | **32** | 37692 | **3394** | 38222 | **945** |
| 256-wire, hidden rank 64 | 784 | **64** | 85456 | **12212** | 85785 | **2506** |
| 256-wire, rank 20 plus one | 621 | **21** | 68242 | **4784** | 68473 | **1359** |

Across the *entire* panel, available previous controls vs retained R30 portfolio: T 4965 -> **301**, CX 256235 -> **27738**, depth 259352 -> **7645** (15 wins / 3 ties each; maxima dominate totals). These large reductions are deliberately **structure/adversarial discovery tests**: hidden-identity fixtures are designed to contain large redundant presentations, and on wide connected circuits the older R29 full-block heuristic is outside its documented scope. The previous available control there is the earlier exact diagonal parity walk plus terminal map, not an exhausted R29 search. R29 full-block heuristic also reached the fixed 8-second comparison budget on two smaller cases; completed alternatives retained. Do not equate the aggregate reductions with generic circuit speedup.

Independent PyZX phase-block comparison completed on seven cases: T 64 vs 68 (2 wins/5 ties), CX 753 vs 1027 (5 wins/**2 losses**), depth 533 vs 942 (7 wins). Five selected comparisons timed out at their 15-second budget and six cases had no external run; no wide competitor speed/quality claim. All 16 admitted rank proofs were independently replayed from explicit coefficient lists and recovered physical odd parities. The benchmark generated 74,722 concrete bit-state/phase replay receipts including repeated candidate controls. Every candidate also passes an exact bit-plane phase signature; no dense 2^256 state allocated. Complete Qiskit matrices verified on the small fixtures. The 256-wire rank-tight solver took ~50 s for the final full portfolio (including multiple independently checked linear chart routes), not constant-time or an infinite-power device.

## 2. Mathematical certificate

Let the diagonal phase polynomial be `φ(x) = (π/4) Σ_m c_m parity(m·x)` with `c_m ∈ Z/8Z`, exact values. Its odd part determines the symmetric Boolean tensor `T = Σ_(c_m odd) m⊗m⊗m` over GF(2). Repeated indices encode the linear and pair binary moments, so equality of T is exactly equality of the odd-coefficient syndrome for the phase grammar. Its mode-one flattening has column space `L`. A decomposition of size k gives `rank(flatten(T)) ≤ k`, independent of the number of physical qubits.

### Intrinsic dimension projection: global in the parity grammar

Symmetry means `T` lies in `L⊗L⊗L`. Choose any linear projection `P : GF(2)^n -> L` that is the identity on L. Applying `P⊗P⊗P` fixes T. For *any* candidate odd-parity decomposition, projecting its parity masks through P cannot increase the number of odd terms (zero masks disappear; duplicates cancel). Therefore a minimum in L is a global minimum for the physical parity grammar. It is not restricted to the discovered basis or original support.

For dimension ≤6, the earlier R29 exact binary syndrome/coset enumeration operates in this intrinsic space, up to 2^22 states regardless of physical register width. The rank-6 random phase fixtures at 12, 32, 64 and 128 physical wires each used 4,194,304 states, not 2^n statevector simulation. Even residual coefficients are restored by exact linear/quadratic Clifford phase corrections; they do not increase odd count. Other supplied arbitrary-angle coefficients are preserved in an independent exact residual dictionary. For hybrid phase laws, a T minimum is asserted **only** for their separated modulo-8 component, not for joint approximation of arbitrary angles.

### Polynomial rank-tight solver

In intrinsic coordinates of dimension r, define the quadratic moment `Q = Σ_m m mᵀ` and symmetric slices `S_i = Σ_m m_i m mᵀ` over GF(2), odd terms only. If a length-r decomposition exists, its r columns form an invertible matrix V. Then `Q = VVᵀ` must be invertible and `S_i Q⁻¹ = V diag(V_i) V⁻¹` are commuting idempotents. Simultaneously split the joint eigenspaces into one-dimensional directions, verify the recovered r-term tensor exactly, and the rank lower bound is attained. Failure of these necessary rank-tight conditions is an obstruction, not permission to pretend that rank alone is the optimum.

A successful rank-plus-one route subtracts one parity term, recovers an independent rank-tight remainder and verifies the whole tensor. If the rank-tight conditions fail, a length-r decomposition is impossible and the verified r+1 solution attains that stronger lower bound. Independently computed quadratic ranks in all five planted rank-plus-one fixtures were r−1, proving the rank-tight obstruction without trusting the synthesis code. Explicit physical parity coefficient lists, basis directions, odd support, independent flattening pivots and tensor digest are archived as `proof-witnesses.json.gz`.

### Optional stronger rank+2 obstruction

Any decomposition of length r+1 or r+2 spanning L contains r independent directions; removing respectively one or two of the other directions leaves a rank-tight tensor. If r is small enough, exhaust all nonzero single or unordered pair directions. The direct exact recovery or exhaustive failure establishes a stronger lower bound. The optional pair search is bounded to intrinsic rank ≤8 and 32,640 pair attempts, not an unrestricted exponential solver. The ordinary default does not perform it.

## 3. Adversarial proof, not just optimization

The 12-physical-wire, intrinsic-rank-8 control was correctly refused by the normal bounded route. With the optional stronger proof, all **255 single deletions and 32,385 unordered distinct pairs** were exhausted. No rank-8, rank-9, or rank-10 decomposition exists in the exact phase grammar. Since an 11-term decomposition is already present, the exact optimum is **11**; rank is eight but rank alone is insufficient. Every emitted variant independently checked on **all 4096 computational-basis inputs**, including the exact affine output and phase. The measured previous circuit remains the more efficient CX route for this case; the improvement is the proof, not a fake gate saving. The 32-wire/rank-12 control remains unresolved under the admitted bounded search.

## 4. Faster exact checker and linear synthesis

Instead of expanding every parity into cubic monomials with a large dictionary of Python objects, record linear mod-8 bitplanes, quadratic mod-4 bitplanes and the bitpacked cubic tensor. Equality is equivalent to the old exact modulo-8 certificate; tested on 1–6-bit truth tables, independent old verifier, tampered residual and terminal maps. The independent stream parser tracks binary rows and phase coefficients directly, without invoking full Clifford transport for every native gate, supports up to 1,000,000 gates, and refuses malformed operations.

| Paired checker benchmark | Old median | New median | Speedup |
|---|---:|---:|---:|
| 32 wires / 64 phase terms | 51.82 ms | 6.22 ms | **8.33x** |
| 64 wires / 64 phase terms | 413.90 ms | 14.89 ms | **27.80x** |
| 128 wires / 32 phase terms | 2435.21 ms | 25.28 ms | **96.32x** |
| 256 wires / 12 phase terms | time budget exhausted | 62.75 ms | no ratio claimed |

At 64 wires, traced Python peak allocations fall from 4,849,832 to 325,096 bytes (93.30% lower). This is **checker** performance on the stated paired CPU cases, not whole simulator speed or physical hardware energy. The 256 comparison timed out on the combined old verification/timing step, not a measured per-call rate.

R30 also factors the even residual's symmetric second moment (rank-one diagonal pivots and alternating rank-two pivots expressed by three parity directions), maps the residual to S/Z parity gates, and independently certifies that phase law. It avoids expanding, e.g., one S on a wide parity into thousands of CZ gates unnecessarily. Both direct parity and physical Clifford residual routes remain available.

Relative binary linear chart synthesis now deduplicates block signatures, with parallel tree reductions and dirty fanout where beneficial; primal/transposed elimination, prior scalar and earlier nonparallel variants all verified by exact row replay. It yields the following on fresh dense 256-wire relative maps:

| Linear map | Prior scalar | R30 best | External best tested |
|---|---:|---:|---:|
| CX count | 32603 | **17195** | 49597 |
| Depth | 18683 | **1687** | **1233** |

The external comparison includes Qiskit PMH across multiple section sizes and the independent line KMS depth synthesis. KMS wins the depth objective; retaining it as a control matters. The R30 chart count improvement is not a theorem of globally minimal CX, and the different depth/count winners need not be the same circuit. All linear candidates are exactly row-replayed. Public intrinsic routes retain count-, depth-, legacy and scalar-chart alternatives.

## 5. Real circuit breadth and prior benchmark retention

- Re-proved **24/24** exact R29 small phase minima; aggregate T and CNOT unchanged at 169 and 382, depth 490 -> 489. This is expected because R29 was already exact on these small instances.
- 14 ordinary earlier algorithm-family full-unitary cases (random Clifford+T, Grover, coherent repetition, mixed-radix arithmetic, phase cube): retained R29 CX 725 -> 725, depth 1048 -> 1047, 244 new route receipts, no correctness refusals. **No broad superiority claim** from a specialized rank algorithm.
- Seven completed non-diagonal/noncommuting hidden-phase programs with signed symplectic transport: T 388 -> 190 (PyZX 312), CX 1183 -> 872 (PyZX 2323), depth 1127 -> 859 (PyZX 2450). Four independent coherent state replays per admitted circuit. The eighth planned 12-wire case exceeded practical comparison time and was stopped, not recorded as a win. These are hidden-structure challenges, not independent natural circuit distributions. Per-commuting-component minima are not unrestricted circuit-wide T minima.
- R29's unchanged observable rubric and modeled noise results remain the general validated benchmark. R30 does not add a new hardware/CI/scalability score, and the hybrid quantum LLM has not been retrained or evaluated with these circuit changes. A matched LLM evaluation is necessary before any model-level quality/latency claim.

## API and reproduction

```python
from axiom_gtc import intrinsic_phase_synthesis, full_unitary_r30_candidates
proof = intrinsic_phase_synthesis(n, primitives) # pure pi/4 phase grammar
# optional exact rank+3 obstruction in small intrinsic subspaces
proof = intrinsic_phase_synthesis(n, primitives, peel_cap=255, pair_cap=32640)
# General opt-in full-unitary candidate portfolio, preserve R29 where supported.
portfolio = full_unitary_r30_candidates(n, primitives, include_intrinsic_symplectic=True)
```

The result carries `admitted`, `rank_lower_bound`, `proved_lower_bound`, `optimal_t` (None on refusal), method, explicit basis and physical odd support, and candidate programs. Hybrid `intrinsic_hybrid_synthesis` preserves residual arbitrary angles and scopes the minimum to modular part. Pure phase width ≤256, stream gate cap ≤1,000,000, rank proof recovery ≤128, exact coset state cap ≤2^22, one-peel cap ≤4095, two-peel cap ≤32640 and intrinsic rank ≤8. Symplectic windows bounded to 64 wires / 4096 input primitives, full R29 portfolio default retained at ≤24 wires. Standalone complete-unitary transformations are projective; controlled-subroutine embedding must track scalar phase separately. Runtime equivalence enforced for every emitted route.

`benchmarks/intrinsic_phase_rank_r30/` contains raw compressed receipts, explicit input coefficients/physical rank witnesses, regression evidence, and summary. Reproduce with `benchmark_intrinsic_rank_r30.py`, `benchmark_quadratic_rank_r30.py`, `certify_intrinsic_rank_r30.py`, `benchmark_phase_moment_checker_r30.py`, `benchmark_blocked_linear_r30.py`, `benchmark_rank_obstruction_r30.py`, `benchmark_r29_phase_replay_r30.py`, `benchmark_intrinsic_incumbents_r30.py`, `benchmark_intrinsic_symplectic_r30.py` and `summarize_intrinsic_phase_rank_r30.py`. Independent programs: Qiskit 2.6.3 and PyZX 0.10.9; bit-sliced input checker does exact concrete phase actions. Local regression **98 passed, 11 subtests**. External CI billing lock previously confirmed; no hosted pass credit. External tool verification is not independent AI review.
