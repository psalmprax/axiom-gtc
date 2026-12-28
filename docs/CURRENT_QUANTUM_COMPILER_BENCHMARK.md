# Current quantum-compiler benchmark: R30

**R30 is the canonical incumbent.** Its verified implementation is [297dd5d](https://github.com/psalmprax/axiom-gtc/commit/297dd5df8c47f64ce8800eaef71074ab50116791). R29 stays frozen as a historical comparator, not the next research starting point. Future compiler research starts from R30's portfolio and uses the best independently verified route per workload and primary objective; R29 fallbacks remain part of that portfolio when R30 has not improved or retested a case.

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

| Suite | R30 portfolio incumbent | Provenance |
|---|---|---|
| Complete-unitary broad 40 programs | 2,212 aggregate CNOT; 2,818 depth | R30 rechecked 14 selected ordinary families, 1 depth improvement; other results inherited from R29 |
| Frozen 144 singles / 24 joint readouts | 129/144 CX wins, 144/144 depth wins; joint CX 2,985 at same 72 settings | Independently recompiled and replayed by R30 |
| 12 constrained topology programs | 1,164 CNOT; 1,288 depth | Inherited R29 |
| 24 exact phase-grammar controls | 169 T; 382 CNOT; 489 depth | R30 re-proved all minima, one aggregate depth improvement |
| 18 intrinsic-rank challenges | 301 T; 27,738 CNOT; 7,645 depth | R30 measured, structured cases; 17/18 exact minima including bounded extended proof, unresolved case retained as incumbent control |
| 7 completed hidden non-diagonal programs | 190 T; 872 CNOT; 859 depth | R30 measured; eighth case outside comparison budget |

Different objective winners may be different exact circuits. These rows are separate workloads, not a single combined score. For the new R30 intrinsic and hidden non-diagonal panels, earlier available R29 algorithms were comparison controls, not frozen prior R29 panels. Some wide comparison arms were refused or timed out; see the full [R30 results](AXIOM_R30_INTRINSIC_TENSOR_RANK.md).

The **R30 general observable rating is independently measured at 9.340278/10**, equal to R29 on the unchanged rubric. See [R30 observable rating replay](R30_OBSERVABLE_RATING.md). The rubric does not award additional points for the new intrinsic-rank T-count proofs. R30's intrinsic exact minima, checker speed, linear-chart and ordinary replay results are the new measured performance controls. R29 topology and modeled-noise data are inherited unchanged. Real hardware, hosted CI and arbitrary dense quantum simulation are not verified by these receipts.

## Hybrid quantum LLM

R30 is the compiler baseline to use for the *next matched evaluation*, not a claim that the model has already been updated or trained with R30. The LLM remains a separate acceptance track. Preserve its frozen training/evaluation splits, parameters, training budget, exact gradient checks, accuracy/perplexity and end-to-end inference measurements. Compare the previous model/compiler and R30 on identical data; do not infer model-quality gains from phase counts alone.
