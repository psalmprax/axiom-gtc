# Geometry-driven, verified hybrid scientific system

This is an opt-in experimental architecture, not a promoted model or general-purpose LLM. Frozen GTC parent `164393113f130fb025f8f2312e7a29b3500d630f`; no frozen checkpoint, T12 code or defaults changed. The new planner, theorem ranker, recurrent memory, and exact equation discovery are specialized modules connected through one runnable research entry point. They are not falsely presented as a single network trained end-to-end on all tasks.

## Five implemented upgrades

| Requested capability | Actual implementation |
|---|---|
| Tensor geometry | Structured factorization of causal attention/FFN in opt-in `stem_geometric_adaptive.py`; rank plan and checkpoint data pinned |
| Selective quantum compute | Causal input novelty plus max-gap anchors, no future tokens or PAD evaluated; actual circuit row counts measured, not estimated |
| Recurrent reasoning | Native learned action ordering + recurrent solved-state reuse, bounded active measurement/refinement loop for compositional rational equations |
| Verified research memory | Version/digest-pinned typed proof/countermodel memory with independently checked alpha replay; separate exact rational primitive plan store with revalidation, no hidden test answers |
| Independent verification | Independent authored constructive panel, named proofs, verified Kripke countermodels, generated countermodel search, exact algebraic checking, Lean kernel proof receipts |

### Neural planner

Seed 261247 adaptive geometry hybrid: 51,881→36,289 parameters (30.05% fewer), 207,524→145,156 FP32 parameter bytes, 32,160→8,424 simulated quantum circuit rows on the heldout greedy generation panel (73.81% fewer). 360/360 exact plans on each of two panels, 2,160 independent numerical executions. Measured fresh-process test median 1.173s vs fixed-geometry hybrid 1.487s, but frozen hybrid 1.047s and dense classical .471s. Process RSS adaptive 242,928 KiB vs frozen 239,528 KiB: weight savings did not reduce process memory. Equally continued dense models have substantially lower NLL than compressed ones, so accuracy tie on the bounded known-family tests must not be interpreted as matched total quality. See [STEM_GEOMETRIC_ADAPTIVE.md](STEM_GEOMETRIC_ADAPTIVE.md).

### Integrated compositional discovery

Nine model arms (four frozen seed/mode controls, five continued/geometry models) each generate eight primitive plans on held-out prompt bindings. The independent SymPy rational expression checker validates each primitive against the named known mathematical specification, not a hidden composite answer. All nine admitted eight primitives, yielding 144 distinct rational expression classes from 256 syntax candidates. The integrated controller repeatedly requests exact observations, removes incompatible expressions and only returns a unique member of the registered complete finite library; if a primitive is missing, it abstains for the whole family. It checks all expressions on the measurement and independent holdout points via a separately coded exact rational reference. Each model recovered 64/64 hidden composed laws on each of two disjoint panels (128 total per model, 1,536 independent heldout numeric checks/model), zero incorrect certification. Per panel, 16 inconsistent and 16 ambiguous controls abstained. Minimax and first-separating tie at 34 and 27 extra queries respectively; no active measurement superiority here. These are new held-out combinations of familiar primitive formulas, not novel physical theories.

Verified primitive memory stores only known-spec rational plans and their independently checked symbolic relation, model/checkpoint pinned. On full integrated replay, adaptive hybrid generation+proof for eight plans took ~.076s and revalidated memory lookups ~.009s; cache is much faster on repeated known primitives, not new mathematical reasoning. All nine persisted memories are in `benchmarks/data/stem-integrated-plan-memory/`.

### Recurrent constructive proof memory and independent panel

Training-only typed memory: 628 entries, ~95 KB, 9,260 precompiled alpha variants, each independently checked. At a 16-node budget, hybrid memory 229/240 versus direct215; classical memory229 versus direct216. At 128 nodes, both native learned modes maintained236/240, hybrid3039→2553 expanded nodes; no consistent wall-time speed win. Symbolic+memory 235/240 is faster at 128. All 48 false controls refuted; four classical-only formula controls abstained. See [STEM_VERIFIED_RESEARCH_MEMORY.md](STEM_VERIFIED_RESEARCH_MEMORY.md).

The **independent authored panel** has 55 formulas; one previous alpha-equivalent statement p26 excluded, leaving 38 constructive valid and 16 invalid controls (including 11 classically valid but constructively invalid). No label or authored countermodel enters search. A distinct Kripke model finder enumerates bounded finite rooted posets/monotone valuations and independently validates any refutation. All 16 are refuted by every integrated arm, with no false proof.

| 128-node integration | Proved /38 | Refuted /16 | Search nodes | Full-run median seconds |
|---|---:|---:|---:|---:|
| Focused symbolic |38|16|685|0.0153|
| Hybrid native |37|16|795|0.2179|
| Hybrid + frozen memory |37|16|727|0.2612|
| Classical native |37|16|794|0.2042|
| Classical + frozen memory |37|16|726|0.1908|

Proof reuse improves node count, not a general hybrid performance advantage. Strong independent symbolic search remains fastest and most complete here.

## Bounded ASGM-inspired organizational evolution

Inspired by [ASGM](https://arxiv.org/abs/2612.12732) and the [original Gödel Machine](https://arxiv.org/abs/cs/0309048). This is not a reproduction or autonomous code rewriting: an immutable declarative role registry allows only symbolic, native hybrid, native classical, memory and bounded fallback roles. Fixed verifier and total proof budget 32. Fifteen workflow variants evolve by seeded archive mutations of role order, fallback, memory flag and budget split. Score only the development panel (61 constructive, 16 invalid), then freeze selection before independent evaluation. All 77 development cases certified by the seed hybrid; selected hybrid+memory uses 174 vs267 nodes (34.8% fewer). On the untouched 54 authored rows:

| Workflow | Proved /38 | Refuted /16 | Nodes | Median seconds |
|---|---:|---:|---:|---:|
| Initial hybrid |35|16|564|0.437|
| Initial classical |35|16|564|0.441|
| Fixed focused symbolic |36|16|671|0.143|
| Evolved hybrid+memory |36|16|513|0.292|

Selected workflow improves the original hybrid by one proof and 9.0% fewer nodes; ties strong symbolic on coverage and has fewer nodes, but **symbolic remains faster**. This bounded result does not establish self-improvement in general or quantum superiority. The immutable verifier is never mutated. No external actions, credentials, deployments or self-modification.

### Paper-informed follow-up (structural novelty and evolution memory)

After reviewing ASGM's full [method, sections 4.1–4.3](https://arxiv.org/html/2612.12732v1), we implemented the additional architectural ideas explicitly as a bounded declarative adaptation: fingerprint = registered roles, fixed role/tool grants, actual observed role transitions; Jaccard structural distance; parent sampling weighted by development accuracy, number of descendants and novelty; failure-category groups with structurally distinct donors; append-only attempted-mutation ledger, including rejected duplicates and performance regressions; and separately frozen independent evaluation. The protected verifier and authorized registry cannot be changed by this experiment. Unlike ASGM, no LLM authors arbitrary executable role code, no code self-rewrites occur, and the budget is fifteen scored workflows. This is not a reproduction of their multi-benchmark agent experiment.

The follow-up selected the same memory-enabled hybrid from the first search (174 vs267 development nodes), with 15 scored systems and 47 attempts: 5 seed, 2 improved, 4 neutral, 4 regressed, 32 rejected duplicate mutations. On a new 120-formula positive panel alpha-disjoint from 1,239 prior formula classes (including original train/val/test, earlier synthetic and independent panels), and 16 separately labeled regression negative controls:

| Workflow | Fresh proofs /120 | Regression refutations /16 | Total nodes |
|---|---:|---:|---:|
| Original hybrid |118|16|1248|
| Original classical |118|16|1245|
| Focused symbolic |114|16|1621|
| First archive winner |118|16|1052|
| ASGM diversity archive winner |118|16|1052|

The evolved workflow retains 118/120 and reduces nodes 15.7% vs original hybrid. It did not improve upon the earlier archive winner or establish a distinct quantum advantage. The earlier authored panel is regression only for this follow-up, not a second unseen claim. All generated proofs and countermodels are independently checked. The extra 764 alternate proof declarations passed Lean, bringing total verified declarations in this batch to 1,380. Evidence in `stem-workflow-asgm-summary.json`, full compressed receipt, and Lean audit.

## Reproduce

CPU Torch and SymPy installed, single CPU threads, GTC source on PYTHONPATH:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_integrated_run.py --work /tmp/integrated-work --out /tmp/integrated-receipts
```

All four routes ran through that single entry. Summary JSON and full compact gzip receipts are committed; `stem-integrated-run-manifest.json` pins raw complete receipts from the same run. For full proof and workflow receipts, `gzip -dc` decompresses .json.gz. The independent model and memory subexperiments have separate receipts. The agent-exported 288 independent proof declarations and integrated 186 + workflow142 declarations (616 original declarations plus 764 follow-up, many alternate proofs rather than distinct discoveries) passed actual Lean 4.19.0, all axiom-free; incorrect and sorry controls rejected. Twenty-two targeted tests passed (3 neural, 9 memory, 5 independent, 5 integration including ASGM archive checks). Native binaries used by the quantum simulator and proof ranker already exist; no new native binary is required.

## Decision

Keep all defaults frozen. The adaptive model is a promising compact, selective-compute option; the learned proof/series-memory controller can improve bounded search, while the strongest symbolic prover remains the right first choice for this panel. The next honest gate is more varied external tasks and matched end-to-end compute, not just further fitting of these known domains. Hosted CI remains unverified.
