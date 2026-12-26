# Beyond the frozen STEM proof benchmark: structural stress

**Purpose:** test generalization of the earlier trained AXIOM-GTC proof-action rankers, and determine whether an apparent node-budget win translates to a practical time advantage. No parameters, memory entries, checker, existing benchmark, or defaults changed. The prior R³ experiments found no hybrid weight-repair gain. This study tests the original frozen checkpoints.

## Independent benchmark construction

Six synthetic constructive families: forked cases, three-way elimination, disjunctive currying, higher-order fork, shared chain and dual negation. Each family has 12 independently certified cases in each of two structural substitution depths (144 positive roots). Explicit reference proof terms reconstruct the formula via an independent typed kernel; neither competing search engine is used for admission. Separately, 18 classical-invalid and 18 classically valid but constructively invalid formulas have independently checked Kripke countermodels. All 180 root alpha classes are distinct and excluded from 1,634 prior root classes, including original training, validation, earlier fresh panels, memory and repair panels. Thirty cases exceed the old 42-token ceiling; positive formulas are at least 18 tokens. These are synthetic structural variations, not an external real-world theorem benchmark.

The prior independent authored panel is used as development data for a finite set of 21 registered single-engine or two-engine portfolio policies. Equal total proof-node cap, no learned checkpoint edits; selected classical 261265 with verified memory (37 positives on development vs 36 for symbolic). The portfolio selection was finished before the new panel was generated. All evaluation methods receive formulas only, not the reference certificates or expected outcomes. Negative proofs fail the independent checker; finite countermodels are regenerated separately. Full frozen panel is stored compressed with its raw SHA-256 in the summary.

## Results: 144 positive formulas

| Frozen proof engine | 16 nodes | 32 nodes | 128 nodes | 2,048 nodes |
|---|---:|---:|---:|---:|
| Focused symbolic baseline | 57 | 88 | 139 | 144 |
| Hybrid 261264, plain | 97 | 121 | 131 | 139 |
| Hybrid 261264 + verified memory | 108 | 122 | 131 | 139 |
| Hybrid 261265 + verified memory | 102 | 117 | 127 | 134 |
| Classical 261264 + verified memory | 98 | 117 | 126 | 134 |
| Classical 261265 + verified memory (selected on dev) | 103 | 118 | 128 | 137 |

At cap 32, hybrid seed 261264 with memory proves four more than the strongest matched classical learned control and 34 more than symbolic, with 2,186 positive-case node expansions versus 2,271 and 3,207 respectively. At cap 16 the same hybrid achieves 108 vs 103 (strongest classical) and 57 (focused symbolic); seed 261265 does not reproduce the matched-seed advantage. At cap 128 and beyond, strong symbolic search is more complete. Node-count definitions differ by search algorithm, so equal node caps are not equal elapsed compute.

Descriptive paired comparisons are in the summary: at cap 16, hybrid seed 261264 wins 12 cases and loses two against its same-seed classical memory control (exact McNemar p=0.01294 unadjusted); seed 261265 wins three and loses four. At cap 32 the first seed wins eight and loses three (p=0.22656). Related templates and multiple comparisons limit interpretation; no robust cross-seed superiority.

## Matched response-time thresholds

Three interleaved repetitions on the same host, same 2,048-node ceiling, preloaded native models and frozen prepared memory; cold per-arm Python memoization. Count only proofs returned within a common latency threshold, including independent proof check. These thresholds **do not** enforce cancellation at the deadline and are not an energy benchmark. Medians across repetitions (positive cases only):

| Engine | ≤0.5 ms | ≤1 ms | ≤2 ms | ≤5 ms | ≤10 ms | Total median ms |
|---|---:|---:|---:|---:|---:|---:|
| Focused symbolic | 118 | 138 | 142 | 143 | 144 | 52.92 |
| Hybrid 261264 plain | 48 | 98 | 119 | 128 | 134 | 648.97 |
| Hybrid 261264 memory | 17 | 57 | 106 | 121 | 129 | 1686.22 |
| Classical 261265 plain | 37 | 91 | 117 | 126 | 131 | 788.81 |

Symbolic is about 12.26× faster than the best elapsed hybrid arm on this positive panel and returns more proofs. **No overall hybrid superiority.** The positive result is a bounded node-budget advantage; improvement should target proof routing and actual execution latency rather than adding quantum features indiscriminately. The timing comparisons have only three host-local repeats, not production-service latency estimates.

All 36 invalid cases independently refuted, no invalid proof accepted, 1,434 Lean 4.19 axiom-free declarations including reference and alternative proofs (not 1,434 distinct discoveries), incorrect and sorry controls rejected. Three focused tests pass including budget and invalid proof controls. No model promotion, no stage merge, no claim of external generalization or quantum hardware advantage.

## Reproduce

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_structural_stress.py --out stress.json --panel panel.json --lean-out proofs.lean
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_structural_stress_timing.py --panel panel.json --out timing.json
python benchmarks/stem_lean_verify.py --lean lean --files proofs.lean --out checked.json
PYTHONPATH=src python tests/test_stem_structural_stress.py
```

Receipts and frozen proof panel are gzip-compressed; decompress for byte-level comparison against raw-file hashes. Frozen existing model binaries were used as-is, with hashes in the receipt.
