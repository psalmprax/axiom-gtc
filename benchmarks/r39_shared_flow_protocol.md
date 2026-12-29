# R39 preregistration: coherent shared-query partition contraction

Base: 8ab5a1fa69a01f64ca243ad8521bb919a20fb8db (R38 frozen).
Hypothesis: multiple requested Pauli expectations share the same native gate
history geometry. Transport affine Pauli masks once with vector-valued
observable offsets. Retain all legal branches; queries in which an axis
commutes force its branch off. Solve terminal affine constraints with a
shared coefficient matrix and query-specific constants. A local factor
is shared by exactly those queries with the same offset signature. At each
elimination bucket join the query partitions, multiplying one table per
distinct pair, never sum different queries. Explicit partition maps preserve
every original readout. R38 directed scalar code remains untouched.

Fixed first policy: deduplicate identical (x,z) readouts; build coarse native
causal cones from support; group queries greedily by pairwise Jaccard >=0.70
and maximum 12 queries. Use common affine and rolling charts with bounded
separator planner; select using structural entry work only. Try joint route
only for groups of at least two; any refusal splits/falls back to R38. No
numeric answer for route selection. Compare end-to-end to the exact same
R38 entry point (cold trig cache; matched CPU threads), record partial
admissions and all slowdown/cap cases, including exact fallback cost. Report
logical table entries with partition class count, not claimed RSS.

Frozen panel: all 24 original R38 seeds 38000..38011, 38100..38105, 38200..38205
with identical native gates and query batches, including dense controls.
Use retained independent Aer dense/MPS and direct/tree tensor receipts for
correctness and comparator context. Re-run R38 CPU time on same process
conditions rather than treating historical timing as fixed.

New panel (before any measurement):
- seeds 39000..39005: native connected non-tree random ring/ladder, irregular
  grid and dense controls (12,16,24,32,16,20 wires), same three dense/global
  queries and 12 local readouts in correlated or distinct cones.
- seeds 39006..39011: connected irregular native paths/ladders
  (24,32,48,64,96,128 wires); 24 or 48 local Pauli readouts over multiple
  overlapping neighborhoods, not all duplicate. Native Clifford layers and
  independent continuous-angle directions. No planted factor metadata.
- Aer dense <=20, MPS <=63 physical and graph-aware reordering where
  feasible; independent reference queries may time out. Wide circuits
  cross-check against exact R38 and independent direct native gate tensor
  contractions. No claim about arbitrary many-qubit full states.

Holdout: seeds 39100..39105 using the same generators and query policy
after any documented refinement, all refusals retained.
Admission requires certified interval width <=2e-8 and agreement within
1e-8 of available independent references. Compare measured time, admitted
readout count, logical entries and modeled factor operations. A slower or
refused case is not a speedup. No universal superiority claim.
