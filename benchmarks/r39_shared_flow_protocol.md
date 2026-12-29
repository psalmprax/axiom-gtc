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

## B: deterministic affine constraint quotient (after frozen A, before B)

A preserves 128/144 frozen readouts and wins 16/19 jointly complete cases.
Dense non-tree refusals remain. A rolling trace introduces deterministic
XOR equations that can be solved symbolically before numeric contraction.
B eliminates unary/binary equations and low-growth ternary/quaternary
equations using a fixed structural table-cost rule. Verify the resulting
affine substitution and independent rank of eliminated constraints; retained
factor literals must reconstruct from the original trace. This is a true
bijection of satisfying histories, not postselection. Try this chart first
on groups with more than 32 genuine branch choices. Keep A for small groups
and as fallback when B refuses; compare all original/new cases without
discarding losses. Holdout seeds remain 39100..39105 untouched.

B also uses an exact compact causal wire chart. For a group whose reduced
wire domain is <=8, try the existing certified untruncated shared affine
state/correlation algorithm first; for larger groups use it only after
Pauli separator refusal (subject to the same table cap and aggregate
per-query work allowance). This does not claim a new statevector method:
it is a complementary existing certified representation. A limited
coherent separator cutset (<=4 sliced history variables) may sum all
2^k fixed-bit slices when a relaxed plan is near the cap. Total slice
work is preflighted; there is no dropped history or stochastic approximation.

Pre-panel B policy fixed from structural diagnostics (not holdout): compact
wire charts <=12 may use the affine route only if rank <=10 and modeled
work <=100,000. For larger/high-branch compact graphs (<=16 wires) with at
least as many distinct native entangler edges as wires, use the bounded
shared affine route before expensive separator planning. Tree-like groups
keep sparse quotient priority. Report actual chosen representation and
allocated logical coefficient entries separately, including the additional
slice result storage. This prevents a cheap tree separator from being
unconditionally replaced with a dense state chart.
