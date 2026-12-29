# R38: certified collective phase geometry
Status: experimental, no change to default compiler, historical ratings or competition submissions.

We no longer optimize T gates in isolation. For an exact diagonal Clifford+T phase law, the odd parity set has a cubic GF(2) signature. We seek alternative representations, independently restore the even Clifford phases and emit actual CNOT/single-wire rotation programs. The resulting resource frontier distinguishes lower T count from lower CNOT count and logical depth, with hard caps and refusal.

## Mathematical routes
1. For a fixed translation z, the existing pair-move constraints become a binary linear code. Project its kernel into all disjoint pair-collision indicators jointly. Maximize weighted Hamming weight (each normal pair removes two odd parities; the zero pair removes one; a newly activated singleton zero incurs one). Enumerate the image exactly up to rank 16; otherwise bounded ascent, and no global claim. The 48-panel matched rerun tied the older method in aggregate and every individual case. Exact per-direction optimization is an algorithmic verification improvement, not a measured T-count win.
2. **Four-dimensional affine geometry:** every Boolean monomial of degree <=3 sums to zero over a 4-flat in GF(2). Symmetric difference with the 16 points (omitting zero from the odd count) leaves the cubic tensor unchanged. Search dense 2D translation directions, then solve the quotient 2D face exactly with disjoint same-difference pairs; restrict candidate directions. This discovers joint cancellations without a gate-by-gate move.
3. **Neutral geometry:** use the joint nullspace of moment and collision constraints to change representation without changing T count, then optimize a bounded beam. This searches the equivalence manifold, not just immediate decreases. Pair-collision energy is a heuristic, not a proof of future advantage.
4. **Intrinsic projection:** the flattening support L is fixed under every projection from the factor span E onto L. An optimum projection has a subspace of quotient differences associated with collisions or zero removals. For defect <=2 enumerate every independent basis of these observed differences, then complete arbitrarily; established collisions persist and merging groups cannot increase the odd count. This proves exact optimum *among projections* if the bounded census completes. Two real blocks completed (132->128 vs canonical 129; 61->59 vs canonical 60); defect-two Grover block hit cap and retained 112, no optimum claim.
5. All selected phase laws receive exact mod-8 lower-degree phase restoration and an independent full circuit signature check. Local parity walk is identical for all candidates. Hard CNOT/depth/T limits select only feasible Pareto candidates, or explicitly refuse.

## Frozen 48 external no-gadget R34 input tensors
Starting points are archived certified R34 odd decompositions, not raw published matrices; one R34 timeout row uses its earlier archived equal-count R29 witness. The same cubic tensor was independently checked with the source in R34; this continuation restores the full phase law of each starting decomposition, not an unmeasured original circuit. AlphaTensor counts are offline external no-gadget results, not same-run timing.

| Route | Total odd T | Scope |
|---|---:|---|
| Original external raw tensors | 3971 | Historical R34 |
| R34 | 3226 | Frozen reference |
| Previous pair move rerun, 1500 checks | 3151 | Matched continuation |
| Collective image search, same budget | 3151 | Matched continuation |
| Four-flat route | 3131 | Additional search budget |
| First-pass verified portfolio | 3109 | Includes neutral / projection on hard cases |
| Alternating continuation portfolio | **3095** | Extra work on 21 preregistered R34 deficits |
| Published AlphaTensor | 3057 | External offline reference |

Final T-minimum route wins 3, ties 33, loses 12 against AlphaTensor. The previous R34 result was 1/26/21. Gap narrows from 5.53% to 1.24%, not eliminated. Twenty rows improve versus R34. On the 21 historically losing rows, additional alternating continuation wins 2, ties 18, loses 1 versus an extra old pair rerun from exactly the same R38 seed; final portfolio retains both options. Because the external panel is reused, this is a measured continuation, not a fresh generalization claim.

Resource trade-off (all 48 starting phase laws synthesized with identical parity walk):
| Policy | T | CNOT | Sum of per-case logical depths |
|---|---:|---:|---:|
| R34 seed | 3226 | 25308 | 26713 |
| Lowest T (ties by CNOT/depth) | 3095 | 26088 | 27525 |
| Per-case no CNOT/depth regression | **3184** | **24902** | **26343** |

The no-regression policy improves T in 12 rows and never worsens CNOT or depth in any row. This is a useful resource-aware improvement but not 3095 T under fixed CX/depth. Counts are ideal logical gate resources, not routed hardware cost. Do not market the T-minimum branch as a universal improvement.

Reproduce via scripts benchmark_r38_collective_phase.py, benchmark_r38_neutral_phase.py, benchmark_r38_intrinsic_projection.py, benchmark_r38_phase_portfolio.py; protocol and full receipts under benchmarks/. Eight focused tests include 100 exhaustive nullspace maximizations, 50 independently brute-forced quotient cases, exhaustive small intrinsic projections, neutral invariance, malformed input/resource refusal and 320 independent phase-basis replays. Budget caps bound the routes. No hosted CI or physical execution is claimed.
