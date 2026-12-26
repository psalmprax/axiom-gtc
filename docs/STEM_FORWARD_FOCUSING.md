# Proof-producing forward focusing and cost-aware fallback

Continuation of [the exact acceleration and selective router](STEM_FAST_PROOF_EXECUTION.md): the previous selective route solved 140/144 within a 128-node budget and reduced simulated quantum-feature rows by 57%, but the unrestricted symbolic solver remained faster. This study addresses the symbolic bottleneck directly. All existing model weights, benchmarks, memory, proof checker, and defaults are unchanged.

## Algorithm

Use constructive natural-deduction terms and deterministic forward saturation of exact facts, with typed let-bindings for conjunction elimination and modus ponens. Stop saturation when the desired goal or one half of a disjunction is solved. Try case analysis early when multiple disjunctive assumptions remain; compare a late-case control. Positive proof reuse is keyed by exact ordered context and goal. The bounded negative-search cache is only a pruning heuristic (it does not assert a disproof); the algorithm is not claimed complete for arbitrary formulas. Every attempted goal expansion and each admitted forward-derived fact costs one budget unit. Independent final term verification remains mandatory. This is a more conservative fact charging convention than counting a two-projection context extension as one transition; node units across algorithms are not identical CPU costs.

An optional ranker *only* permutes legal case actions when there are at least two eligible disjunctions and the context remains within the original model's 12-premise domain. Compare fixed ordering, classical structural closure heuristic, actual frozen hybrid neural ranker and matched classical learned ranker. A malformed action permutation is rejected. No checkpoint, proof verifier, source-editing agent or runtime permission is changed.

Three experiments, 180 cases each (144 constructive positives + 36 independently checked Kripke counterexamples), each whole-formula alpha-disjoint from all preceding root classes. Six explicit new proof schemas: crossed disjunctions, continuation bridge, negative pair bridge, case-join continuation, implication distribution, nested union projection. The first experiment changes templates; subsequent experiments use fresh structural substitutions of these six families. Reference witnesses are independently type-checked; model/solver performance does not influence admission. These are synthetic mathematical proof families, not an external real mathematical corpus.

## Experiment 1: six new proof families

Fixed policy selection uses the earlier disclosed fast-execution panel. Evaluate new formula roots only after selection.

| At cap 128 | Correct /144 | Positive expansion units | Median time s |
|---|---:|---:|---:|
| Previous focused symbolic | 132 | 4853 | .04489 |
| New early-case forward | 143 | 2692 | .04689 |
| New late-case forward | 135 | 4820 | .07569 |
| Direct optimized hybrid | 144 | 2233 | .20359 |
| Direct optimized classical | 143 | 2505 | .23837 |
| Previously published selective router | 137 | 2968 | .15663 |
| New dev-selected route | 143 | 2722 | .14048 |

At cap 32 the direct hybrid solved 135/144 versus 119 for forward and 101 old symbolic. The dev-selected route reached 126, behind the direct hybrid and the previous router (132). At cap 2048 both old symbolic and new forward solved 144, but early-case forward was 1.58× faster (.03521s vs .05557s) with 2698 vs 5799 positive expansion units. Thus structural fast path is useful, but a shape router selected on the prior template families did not generalize its advantage.

## Experiment 2: selective learned case ordering and fallback

First fresh panel becomes disclosed development; fixed arms only, select lexicographic proof count / expansion units / evaluated hybrid rows. Direct hybrid selected on all development caps. New holdout formula roots use a different seed and no overlap.

| At cap 128 | Correct /144 | Positive expansion units | Median time s | Actual hybrid feature rows |
|---|---:|---:|---:|---:|
| Previous focused symbolic | 127 | 5826 | .04618 | 0 |
| New forward | 143 | 2847 | .04432 | 0 |
| Forward + structural case heuristic | 143 | 2534 | .05045 | 0 |
| Forward + learned hybrid case ordering | 143 | 2670 | .07660 | 325 |
| Direct optimized hybrid (dev-selected) | 144 | 2109 | .27205 | 1121 |
| Forward then hybrid, 50/50 budget | 144 | 2794 | .09877 | 339 |
| Forward then classical, 50/50 budget | 144 | 2794 | .08749 | 0 |

Forward-then-hybrid reduces native contracted quantum-feature rows by 69.76% and elapsed time by 2.75×, preserving proof coverage, compared to direct optimized hybrid. The classical fallback does equally well and is faster, so no hybrid uniqueness. Those fallback comparisons are prespecified arms but **not** winners under development node-prioritized selection. At cap 32, the structural heuristic proves 135 vs 138 hybrid in .03005 vs .187s (~6.22× faster); learned case ordering is slower and less effective than structural heuristic. Split budgets are disastrous at cap 16 (31/144) because both phases are starved. Do not blanket-enable the fallback at low budgets.

## Experiment 3: cost-aware selection with a third untouched panel

Freeze a policy only if it matches the best observed proof count on **both** disclosed six-family panels; then choose lowest combined recorded elapsed time. At cap 32 this chooses direct hybrid; at cap 128 it chooses forward-then-classical, since both prior panels admit 144/144 and the classical route is cheaper. Only after selection generate third alpha-disjoint roots.

| At cap 128 | Correct /144 | Positive expansion units | Median time s | Actual hybrid feature rows |
|---|---:|---:|---:|---:|
| Previous focused symbolic | 132 | 5246 | .03544 | 0 |
| New forward | 144 | 2978 | .03412 | 0 |
| Forward + structural case heuristic | **144** | 2714 | **.02983** | 0 |
| Direct optimized hybrid | 143 | 2529 | .20316 | 1301 |
| Forward then hybrid | 144 | 3014 | .08406 | 303 |
| Forward then classical (cost-selected) | **144** | 3014 | .07209 | 0 |

Cost-selected fallback generalizes to all 144, 2.82× faster than direct hybrid and with zero hybrid rows. The simpler symbolic heuristic is faster still: 6.81× over direct hybrid, 144 vs 143 problems, within the same nominal 128 expansion units. It is an exploratory heldout comparator, not the preselected winner. At cap 32, hybrid gets 129 vs 128 for structural heuristic, the latter .02909 vs .18145s. At cap 2048, the prior symbolic solves 143 whereas new forward solves all 144, takes .02692 vs .04150s, and uses 2978 vs 6480 positive expansion units. The new fast path improves actual mathematical execution regardless of whether a quantum feature module is useful for a particular input.

**Interpretation:** prefer proof-producing symbolic processing for routine exact logical tasks, with bounded learned fallback only when a validation policy supports it. The new proof engine is not evidence that the quantum-feature branch is superior to classical approaches. Single host, three interleaved or consecutive repeats as recorded; timings include independent verification. No generalized quantum hardware/LLM/storage advantage. All 108 negative controls have certified witnesses and no invalid proof was accepted. 1,121 + 1,558 + 851 = 3,530 axiom-free Lean declarations (alternate/reference proofs, not distinct discoveries), wrong and sorry controls rejected. Five proof and three cost-aware tests pass. No stage merge, production or default change.

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_forward_routing_benchmark.py --out forward.json --panel panel1.json --lean-out forward.lean
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_learned_case_focusing.py --dev panel1.json --panel panel2.json --out cases.json --lean-out cases.lean
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_cost_aware_focusing.py --prior cases.json --dev1 panel1.json --dev2 panel2.json --panel panel3.json --out cost.json --lean-out cost.lean
python benchmarks/stem_lean_verify.py --lean lean --files forward.lean cases.lean cost.lean --out verified.json
PYTHONPATH=src python tests/test_stem_forward_proof.py
PYTHONPATH=src python tests/test_stem_cost_aware_focusing.py
```

All three panels, complete receipts, independent proof exports and verification reports are stored compressed where appropriate, with raw SHA-256 values in the summary. No new native binary is required because the frozen existing verified native ranker is reused.
