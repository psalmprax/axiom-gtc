# R38 pre-evaluation protocol: affine Pauli-flow geometry

Parent: R37 commit 54bc4016e04b73c33f0033234e55d47d1f455ea5.
Hypothesis: exact Clifford affine transport of the two Pauli-coordinate bits,
followed by constrained elimination of branch history variables, can avoid
enumerating all coherent Pauli histories. Unlike R37's global state rank and
coherent factor bridge count, local factor-graph separator width determines
admission. Bound roundoff using complex L1 disks; never silently truncate.
Native gate order and phase are preserved.

Frozen evaluation before measurement:
- 12 seeds 38000..38011, widths 12, 16, 20, 32, 48, 64, 12, 16, 24, 32, 16, 20.
- 6 connected tree/path graphs (including randomized physical wire labels);
  4 irregular ladder/ring graphs, 2 densely connected random controls.
- Random independent non-Clifford rotations and native Clifford entanglers,
  multiple layers; query batch includes dense/global and local signed Pauli
  products. No latent factor labels or target values supplied.
- Independent Qiskit Aer dense (<=20 wires) and MPS, threshold 0,
  physical and graph-aware reordering. Existing R37 unified portfolio using
  its ordinary bounded policy. All comparisons use actual same circuit,
  same queries and one CPU thread; retain all timed-out/refused cases.
- Candidate has a fixed resource cap and structurally selected plan only.
  Admission requires numerical enclosure width <= 2e-8, and agreements
  within 1e-8 from external references where available.
- Report admission, wall time including planning/preparation/query, declared
  live/peak tensor entries and exact semantic scope. Explicitly keep all losses.
  A candidate that is slower is not a speedup, even if a useful new admission.
- Separate holdout seeds 38100..38105, same graph generation policy with fresh
  random wire labels/angles/queries, run unchanged after first panel.

## Refinement B (after first frozen panel, before B/holdout measurement)

First panel retained in r38_pauli_flow_receipt.json, including refusals. Profile
on seed 38004 showed planning and preparation dominated numeric evaluation.
B constructs only structural recipes until a cut is selected; exact constant
phases are removed; bitset elimination gives the same min-degree logic plus a
restricted min-fill fallback. A fixed early acceptance rule (<=100,000 modeled
ring products and separator width <=12) limits portfolio overhead without
looking at expectation values. If global charts are expensive or refuse, try
rolling parity materialization on native wire updates (support limits 1, 2).
Use the same caps and existing frozen cases for diagnostics, then all six
untouched holdout seeds. No positive B results existed at preregistration.

## C: locality-priority resource policy (post B diagnostics)

B's 64-wire timeout was planning, not a contraction failure. A diagnostic
explicit rolling degree-only chart admitted all three 64-wire dense queries
with 1,024–2,048-entry separators. C prioritizes the rolling chart whenever
more than 64 genuine noncommuting history variables remain; the policy
reflects the known graph-planning scaling, not reference answers. A
250,000-work/width-12 cheap acceptance rule prevents spending more to find a
slightly cheaper chart on a large graph. For every other case try the same
fixed list of global/rolling charts, degree-only; no answer-based selection.
Retain C's losses and refusals, replay prior panels, then run fresh 38200..38205
tree seeds with unchanged C. Add independent opt_einsum native gate matrix
reference and exact tree bond-message contraction; these are supplemental.
