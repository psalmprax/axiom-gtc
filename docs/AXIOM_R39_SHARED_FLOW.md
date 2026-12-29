# R39: Exact shared-query Pauli flow, sparse affine quotient and coherent cuts

R38 remains frozen. R39 supports **bounded Pauli expectations from a
computational-basis input**, not arbitrary full-state/unitary simulation,
physical quantum advantage, or quantum hardware acceleration.

## New mechanism

R38 propagated an affine Pauli history independently for every requested
observable. R39 shares the native gate trajectory: each Pauli coordinate
is a pair (binary history mask, vector of query-specific Boolean offsets).
A common rotation choice is introduced whenever at least one query can
anticommute; in every commuting query the rotate-branch factor is exactly
zero, so the common history adds no illegal paths. Clifford conjugation
updates masks and offsets by XOR and contributes the exact complex phase.
The terminal affine coefficient matrix is solved once, with vector-valued
right-hand sides. The independent chart checker tests rank, the substitution
image and the exact inconsistent-query mask. A contradiction witness must
replay to the corresponding query offsets.

Every tensor factor groups queries by their exact offset signature.
Multiplication joins the partitions: two queries share a product iff the
ordered pair of input equivalence classes is identical. No different query
answers are added or averaged. Summation eliminates only history variables.
The independent partition audit verifies each initial signature, exact
separator scopes, and class-expanded work/live-entry caps. Arithmetic
inherits R38's certified complex L1 disks and rational-angle bounds. No
history truncation.

A coarse causal support proof removes native gates disjoint from every
readout in the group. Greedy grouping uses only causal-cone overlap, with
pairwise Jaccard >=0.70, maximum 12 queries; identical readouts are deduped.
A joint refusal falls back to original R38 scalar queries. Thus all R38
admissions are preserved on the tested panels, not assumed for arbitrary
unseen resource schedules.

### B refinements

- **Sparse deterministic affine quotient:** solve unary/binary and bounded
  low-growth ternary/quaternary XOR equations in rolling charts before
  tensor planning. Each eliminated pivot is an exact function of retained
  coordinates. Independently reconstruct the complete substitution in
  reverse elimination order, check rank of eliminated original equations,
  verify all removed affine equations, and reproduce every retained factor
  from its original literal. This proves a bijection of satisfying history
  assignments, not a heuristic omission. Query inconsistencies stay explicit.
- **Compact wire cone and complementary shared affine state:** reindex only
  touched wires and their basis/Pauli masks. Select the existing untruncated
  R37 affine state/correlation routine only under structural rank/work/table
  criteria; this is a complementary existing representation, not a new
  statevector discovery. The aggregate work allowance is bounded by the sum
  of per-query work caps and 100M operations; group live/table caps remain.
- **Coherent separator slicing:** if a near-cap graph refuses, choose up to
  four fixed history variables using overwide structural buckets. Restrict
  every tensor to each possible cut assignment; reuse the exact same
  separator plan and verify query partition invariance. Sum **all** 2^k
  assignment slices with certified binary summation. The total slice work
  and live result storage are preflighted. No Monte Carlo or postselection.

## Evaluation

All original 24 R38 cases were replayed with identical gates and readouts.
A second 12-case connected panel includes previously unseen non-tree and
dense controls plus 24–128-wire local circuits with overlapping, nonduplicate
query sets. The third 6-case holdout was not used for B's route design.
R39-A's earlier receipts remain intact, including regressions and caps.

| Panel | R38 admitted / all | R39-A | R39-B | Complete cases R38 / B |
|---|---:|---:|---:|---:|
| Frozen 24 | 128/144 | 128/144 | **135/144** | 19/24 / 22/24 |
| New 12 | 285/306 | 285/306 | **291/306** | 8/12 / 10/12 |
| Fresh holdout 6 | 71/90 | 71/90 | **76/90** | 2/6 / 4/6 |
| Total | 484/540 | 484/540 | **502/540** | 29/42 / 36/42 |

B certifies 18 additional expectations and loses **zero** previously
admitted readouts in these tests. Independent reference reconciliation:
968 external comparisons (357 frozen, 562 new, 49 holdout) with worst
discrepancy 4.640e-10 (Aer MPS). All intervals enclose reference values
allowing 1e-8 independent reference numerical tolerance. All 484
overlapping R38 values agree within 5.56e-16; largest B-certified interval
width is 2.922e-11. No reference value or accuracy is used in planning.

| B timing versus same-batch R38 CPU route | Both fully complete | Wins | Median ratio R38/B |
|---|---:|---:|---:|
| Frozen | 19 | 19 | **3.863x** |
| New | 8 | 7 | 1.597x |
| Holdout | 2 | 2 | 1.440x |

Frozen aggregate CPU wall time (including partial/refused cases): 14.926
seconds R38, 7.563 seconds B. New panel 17.255→12.106 seconds; holdout
6.447→5.704 seconds. The A-only frozen comparison had 16/19 wins, median
1.621x, so the principal B improvement is the exact sparse quotient and
complementary structural portfolio, not simply vector batching.

All timings include planning/query execution (not imports), one CPU thread,
separate runs on shared hardware with concurrent test processes. They are
observed timings, not guaranteed throughput. Against strongest fully
completed independent external reference on the same query batch:

| Panel | Matched | Wins | Median external/B |
|---|---:|---:|---:|
| Frozen (historical R38 external timing context) | 22 | 22 | 4.343x |
| New (fresh independent Aer / direct gate tensor) | 10 | 8 | 2.861x |
| Holdout (fresh Aer) | 3 | 1 | 0.922x |

Aer 64-wire limit and MPS/timeouts are retained. The independent direct
native gate tensor route checks 96/128-wire local observables without
assuming full-state simulation. Frozen reference includes R38's independent
tree tensor contraction. Holdout Aer MPS timed out on 24 and 32-wire
circuits; no superiority credit for missing external timings.

### Material new admissions

- Frozen **24-wire non-tree 38008**, previously R38 5/6, now 6/6:
  sparse rolling quotient plus two exact cutset assignment slices. The
  independent gate matrix network and Aer MPS match.
- Frozen 16-wire circuits 38007 and 38010, previously R38 3/6 each,
  now 6/6 with bounded shared affine representation. Fresh non-tree 39001
  and 39004 likewise 12/15→15/15.
- Fresh 24-wire 39002 certifies its three dense readouts via two exact
  slices, with all 15 admitted. It was already admitted by R38.
- Three frozen 64-wire tree cases are all 6/6, with measured R38/B ratios
  6.17x, 6.99x and 4.90x. New wide-local 96 and 128-wire circuits both
  certify **48/48** readouts, independently reproduced by native gate TN.
  This is low-cone observable execution, not a general 128-qubit simulation.

### Storage, work, negative results

For class-partition contraction against hypothetical fully replicated
tables on the **same graph**, B uses 18,224,197 vs 18,710,741 modeled
factor operations (2.60% less) and 1,306,613 vs 1,341,950 summed
simultaneous live-entry peaks (2.63% less). This is a structural model,
not allocator or process-RSS evidence. Compared with sequential R38,
B's median logical live-entry peak ratios are 2.12x frozen, 6.28x new,
and 1.82x holdout: **batch execution can consume more peak memory**.
Some routes store state coefficients (complex) and other routes store
real/imag/error arrays, so entry counts are not equal byte units. The
main advantages are measured latency and admissions; no universal
storage advantage.

New 64-wire local seed39009 runs slower (R38/B 0.36x). The strongest
external held-out median is below one. Dense 20-wire controls and some
32-wire irregular graphs still refuse many readouts. No full-state,
unitary, hardware, QEC or LLM breakthrough is claimed.

## Reproduction and explicit opt-in

```python
from axiom_gtc.r39_shared_portfolio import observables_shared_portfolio
r = observables_shared_portfolio(n, gates, [(x_mask, z_mask)], basis=0,
    max_table_entries=65536, max_live_entries=524288,
    max_work=12000000, tolerance=1e-8)
```

Runtime dependency remains NumPy. Independent benchmark dependencies:
Qiskit 2.6.3, Aer 0.18.4, opt_einsum 3.4.0. Batch size <=64 queries,
groups <=12 by default (hard limit 16). R38 default route is not modified.

- [Preregistration and refinement chronology](../benchmarks/r39_shared_flow_protocol.md)
- [A/R38 frozen receipts](../benchmarks/r39_shared_flow_frozen_receipt.json)
- [A/R38 new and external receipts](../benchmarks/r39_shared_flow_new_receipt.json)
- [B frozen](../benchmarks/r39_shared_flow_b_frozen_receipt.json)
- [B new](../benchmarks/r39_shared_flow_b_new_receipt.json)
- [A/B/R38 holdout](../benchmarks/r39_shared_flow_holdout_receipt.json)
- [Holdout independent reference](../benchmarks/r39_shared_flow_holdout_reference_receipt.json)
- [Reconciled summary](../benchmarks/r39_shared_flow_summary.json)

```sh
PYTHONPATH=src python scripts/benchmark_r39_shared_flow.py --panel frozen --out /tmp/frozen.json
PYTHONPATH=src python scripts/benchmark_r39_shared_flow.py --panel new --out /tmp/new.json
PYTHONPATH=src python scripts/benchmark_r39_shared_flow.py --panel holdout --local-only --out /tmp/holdout.json
PYTHONPATH=src python scripts/benchmark_r39_shared_flow.py --holdout-reference-only --out /tmp/holdout-reference.json
python scripts/verify_r39_shared_flow_receipts.py
PYTHONPATH=src python -m pytest -q tests/test_r39_shared_flow.py tests/test_r38_pauli_flow.py
```

Ten focused tests passed (five new and five frozen). New tests include 288
independently dense-checked expectation values, query partition join and
tamper controls, query-dependent incompatible terminal rows, sparse
quotient and exact slice reconstruction, duplicate and disconnected-wire
controls. Full repo CI and physical hardware unverified.
