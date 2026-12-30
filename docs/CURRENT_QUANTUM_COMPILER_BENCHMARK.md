# Current quantum-compiler benchmark: R31

**R31 is the observable portfolio incumbent.** Its [implementation](https://github.com/psalmprax/axiom-gtc/commit/a3a346547c58dd43e2f63ba2e2b221e616402a8d) retains verified specialist and full-unitary results from R30 and R29. Choose the best independently verified route per objective and respect the distinction between transported readouts and full-unitary equivalence.

The machine-readable [current registry](../benchmarks/CURRENT_COMPILER_BENCHMARK.json) pins immutable receipt hashes, implementation commits, workload IDs, physical width, per-objective values and provenance, and explicit proof/admission status. Regenerate and validate it with:

```bash
python scripts/compiler_benchmark_registry.py --check
```

A candidate run can mechanically check its complete matched numeric panel against the current incumbent (provide one row per case containing `id`, `metrics`, `verified: true`, and an independent `receipt` reference):

```bash
python scripts/compiler_benchmark_registry.py --compare candidate.json --suite general_full_unitary
```

This numeric gate refuses incomplete panels, duplicate workloads, invalid or missing metrics, missing verification references, and primary-metric regressions. Independent correctness replay of actual referenced circuits/certificates is still required; an asserted receipt flag is not a proof.

## Active research controls

| Suite | R31 portfolio incumbent | Provenance |
|---|---|---|
| Complete-unitary broad 40 programs | 2,212 aggregate CNOT; 2,818 depth | R30 rechecked 14 selected ordinary families, 1 depth improvement; other results inherited from R29 |
| Frozen 144 singles / 24 joint readouts | 133 CX wins, 11 ties, 5,033 CX and 7,468 depth across singles, 2,788 joint CX at 72 settings | R31 conventional comparison |
| 12 constrained topology programs | 1,164 CNOT; 1,288 depth | Inherited R29 |
| 24 exact phase-grammar controls | 169 T; 382 CNOT; 489 depth | R30 re-proved all minima, one aggregate depth improvement |
| 18 intrinsic-rank challenges | 301 T; 27,738 CNOT; 7,645 depth | R30 measured, structured cases; 17/18 exact minima including bounded extended proof, unresolved case retained as incumbent control |
| 7 completed hidden non-diagonal programs | 190 T; 872 CNOT; 859 depth | R30 measured; eighth case outside comparison budget |

Different objective winners may be different exact circuits. These rows are separate workloads, not a single combined score. For the new R30 intrinsic and hidden non-diagonal panels, earlier available R29 algorithms were comparison controls, not frozen prior R29 panels. Some wide comparison arms were refused or timed out; see the full [R30 results](AXIOM_R30_INTRINSIC_TENSOR_RANK.md).

The [R31 observable results](AXIOM_R31_OPEN_SYMPLECTIC.md) score **9.370833/10** on the fixed internal rubric. R30 scored 9.340278. The stronger terminal-trimmed comparison has a depth loss in one case. These measurements do not certify a hardware advantage.

## Hybrid quantum LLM

Preserve the frozen training splits, budget, gradients and end-to-end inference measurements. [R33](AXIOM_R33_COHERENT_DISCOVERY_AND_INFORMATION_INDEX.md) separately evaluates model quality and predictive memory.
