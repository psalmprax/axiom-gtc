# Faster exact proof execution and selective hybrid routing

The prior structural stress benchmark showed that the frozen hybrid had a low-node-budget advantage but was slower in elapsed CPU time than focused symbolic proof search. This opt-in study addresses two actual bottlenecks. The original checkpoint, solver, persisted memory, independent verifier and prior benchmarks remain unchanged.

## 1. Equivalent execution

A cProfile run of the previous hybrid/memory at 128 nodes on the 180-case structural panel attributed cumulative 0.337 s to premise-memory lookup, 0.312 s to feature construction and 0.088 s to native evaluation (1.025 s instrumented whole run; overlapping cumulative costs are not exclusive time).

* Compile the original first 64 ordered premise candidates for each goal into exact integer membership masks. Only build premise-position maps on a matched candidate; use the original proof remap and type check. The original validated memory is frozen during use.
* Specialize the existing 59 floating features for zero, one or two child states (no change to feature values).
* Cache equal feature vectors within a bounded per-goal scorer and preserve stable action order. Count only actually evaluated native feature rows. These are native CPU evaluations of the contracted quantum observable, not physical quantum circuit executions.

All variants were compared at caps 32 and 128, two seeds per model, original structural regression panel and new independent-certificate synthetic panel (144 positives, 36 negatives, fresh alpha classes excluded across prior panels). Three cold interleaved repetitions per variant, fresh per-goal rank caches. For every run, proof hash, proof status, total nodes, memory hits and local recurrence hits agree exactly with unoptimized execution. The original and fast implementations produce the same proofs and cannot be considered two independent scientific discoveries. All timing is same-host CPU timing, not a production or energy claim.

| Panel / hybrid seed | Cap | Base median s | Optimized median s | Speedup | Native rows before → after |
|---|---:|---:|---:|---:|---:|
| Regression 261264 | 32 | .2647 | .1546 | 1.71× | 1921 → 1512 |
| Regression 261264 | 128 | .4547 | .2794 | 1.63× | 3023 → 1781 |
| Regression 261265 | 128 | .5820 | .3366 | 1.73× | 3406 → 1893 |
| Fresh 261264 | 32 | .2502 | .1571 | 1.59× | 1750 → 1383 |
| Fresh 261264 | 128 | .4086 | .3261 | 1.25× | 2747 → 1668 |
| Fresh 261265 | 128 | .6110 | .3300 | 1.85× | 2721 → 1675 |

Feature-only sometimes beats the score cache; the full paired data retain adverse timings as well. The new in-memory index comprises 5,072 goal keys, 7,344 candidate rows and 1,181 premise bits, builds in about 25ms outside the timed searches, and adds **1,451,900 traced Python bytes retained** (1,515,276 bytes peak) before bounded mask cache fills. It is not a RAM-saving claim. Persisted memory is not duplicated on disk in the implementation. Models are reused unchanged.

## 2. Selective execution policy

A deterministic depth-one decision tree over structural counts selects among 15 registered policies (single route or two routes with fixed budget splits). Selection uses *only the previously disclosed original structural panel*: maximize verified proof count, then minimize positive and total node consumption, then native hybrid rows. No arbitrary agent self-editing or tool access. No test-based selection. All proof-node expansions, including unsuccessful first phases, count against the same cap; each resulting proof is independently checked. The comparison uses matched optimized hybrid/classical seed 261264.

At 128 nodes, the selected rule is: when the number of conjunctions is at most two, use symbolic search; otherwise try the hybrid in the first 25% of the budget and use symbolic search for the remainder. On the prior development panel this routed 143/144. At 32 nodes the selected rule uses classical then symbolic (half-budget) for formulas with at most six implications, otherwise hybrid.

| Fresh, 144 valid + 36 invalid | 32-node proofs | 128-node proofs | 128 positive nodes | 128 median s | Hybrid rows (128) |
|---|---:|---:|---:|---:|---:|
| Symbolic | 92 | 132 | 5125 | .0376 | 0 |
| Optimized hybrid | 123 | 133 | 3620 | .3484 | 1668 |
| Optimized classical | 118 | 133 | 3810 | .3353 | 0 |
| Selected route | **124** | **140** | **3616** | .1529 | 717 |

The router solves **7 more** than either matched learned engine and **8 more** than symbolic at the same cap 128, with 57.01% fewer actual hybrid feature rows and 2.28× faster than optimized direct hybrid. At cap 32 it improves one proof over hybrid and uses 886 instead of 1383 hybrid rows, but elapsed time slightly worsens (.1912 s vs .1813 s). At a larger 2,048-node budget, symbolic solves **144/144** in median .0528 s with 5,872 positive nodes (all 180 rows timed), outperforming the selected router's speed and completeness. Thus no overall quantum advantage or general model superiority. This is a node-constrained improvement and specific measurement of selective use, with a clear practical limitation.

No false proofs on 36 fresh negative controls; witnesses independently admitted when generating the panel. All 1,042 exact-execution proof declarations and 264 selected-routing proof declarations independently accepted by Lean 4.19 (all axiom-free; incorrect and sorry controls rejected). Four execution tests and three router/receipt tests pass. No stage merge or default change.

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_fast_proof_execution.py --out execution.json --panel fresh.json --lean-out fast.lean
python benchmarks/stem_fast_proof_receipt.py execution.json execution-packed.json.gz
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_selective_proof_routing.py --fresh fresh.json --out routing.json
PYTHONPATH=src python benchmarks/stem_selective_proof_routing.py --fresh fresh.json --out routing.json --replay-lean routing.lean
python benchmarks/stem_lean_verify.py --lean lean --files fast.lean routing.lean --out verified.json
PYTHONPATH=src python tests/test_stem_fast_proof_execution.py
PYTHONPATH=src python tests/test_stem_selective_proof_routing.py
```

The execution receipt avoids repeating identical row invariants 12 times; the packing script reconstructs the original semantic JSON exactly and checks equality before saving. Complete per-run timings and path hashes remain. All proof exports, fresh panel, selected routing data, symbolic higher-budget control, index allocation report and summary are committed. Existing frozen native model and proof-checker hashes recorded.
