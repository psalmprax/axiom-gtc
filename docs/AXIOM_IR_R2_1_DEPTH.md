# AXIOM-IR R2.1: exact logical commutation schedule

The R2 gate-minimum observed pair (412 and 1,859 gates, 2,271 total) and R2 alternate 413-gate GF12 circuit remain immutable. This extension changes only the order of the already verified gate occurrences; field source tensor, arbitrary-target interface, CX count, CCX count, width and scratch allocation are unchanged. No additional gate cancellation is applied.

## Schedule construction and independent checks

Positive controlled-X gates commute whenever neither target is a control of the other. The compiler constructs a DAG containing every original-order pair for which that sufficient commutation predicate does not hold. A topological order of this DAG is reachable by exchanges of commuting gates, so preserves the complete Boolean permutation and zero-phase contract. Even if gates commute algebraically, any common physical wire prevents them from sharing a layer.

The search processes each ready frontier into a maximal wire-disjoint layer. It tries eight priority policies (critical-path, wire pressure, combined critical/pressure, fanout, random and three blends) in forward and reverse time, with 16 fixed seeds, for **256 candidate schedules per source**. This is schedule selection, not a held-out workload robustness experiment. The saved schedule stores original gate occurrence indices for each explicit layer. A validator independently reconstructs all noncommuting pair edges, checks each occurrence appears exactly once, checks disjoint wires, and rejects any missing/duplicate occurrence or dependency reversal. Exact whole-output ANF replay independently checks the unchanged arbitrary-target interface, and APEDP's separate evaluator verifies all map/basis/phase and scheduling assertions.

## Exact count-preserving outcomes

| Source | CX | CCX | Width | Extra scratch | Original fixed-stream depth | Selected wire-disjoint depth | Lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| GF12 gate cost winner | 370 | 42 | 36 | 0 | 120 | **76** | 60 |
| GF12 previous depth alternative | 371 | 42 | 36 | 0 | 113 | **76** | 60 |
| GF24 gate cost winner | 1760 | 99 | 72 | 0 | 445 | **272** | 173 |

The R2 413-gate alternative remains available but no longer trades an extra gate for lower observed depth under this scheduling family: both GF12 variants achieve 76. Keep both receipts to preserve source lineage. The gate-cost pair's arithmetic sum of depths is 565 → **348** (38.41% fewer logical unit layers), still 2,271 gates and 141 CCX. The individual lower bounds are the maximum of critical DAG chain and per-wire gate count; neither selected depth is proven optimal. CCX-bearing layers are 34 and 73. The old fixed-stream depth is a control, not a separate hardware benchmark.

## Reproduction

    PYTHONPATH=src python scripts/benchmark_axiom_ir_depth.py
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_axiom_ir_depth.py'

The exact R2.1 payload and layer receipts live in docs/evidence/axiom-ir-r2.1/. APEDP independently verified all three complete gate schedules, 5,265 / 5,282 / 55,817 noncommuting dependency edges, critical bounds 60/60/173, wire loads 40/40/114, and arbitrary-target ANF/phase. No whole-decoder substitution, connectivity/routing, actual hardware latency, gate duration, error-model or official competition claim is made.
