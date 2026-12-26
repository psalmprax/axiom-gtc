# Verified research memory and recurrent proof search

This opt-in experiment reuses independently checked constructive proof terms, not text snippets or unverified model outputs. It wraps the existing STEM typed constructive proof language and action list with the current compiled native classical/hybrid ranker callbacks. The same interface supports fixed and closure-based symbolic rankings. No model weights, production defaults, QEC defaults, or existing proof semantics change.

## Mechanism and trust boundaries

`benchmarks/stem_verified_memory.py` exports `VerifiedMemory`, `solve`, `verify`, and `check_counterexample`. Each successful recursive subgoal is checked with the independent existing type inference routine before entering the per-call recurrent memo. The final explicit proof is checked again. An accepted complete development proof can be admitted to persistent storage with `mem.admit(goal, proof)`; it is independently type-checked, all nested term contexts are reconstructed, unused premises discarded, and the result alpha-renamed and context-ordered with explicit hypothesis-level remapping. Every persisted proof is checked on loading and every retrieved instantiation is independently type-checked. Retrieval is compiled into a deterministic index of alpha variants with a bounded 64-template shortlist for each exact goal; a template can be weakened to a larger context only when its required premises are present and bound hypothesis levels are shifted correctly. Misses fall back to ordinary bounded search. Wrong or missing hypotheses cannot turn an invalid proof into an accepted one.

Counterexamples use exact truth evaluation of classical assignments, not a model score. A classically false proposition cannot have a constructive proof; a classically true proposition is **not** automatically constructively provable. The bounded solver abstains if neither a verified constructive proof nor an explicit assignment is available. The JSON file contains only canonical typed proofs and checked counterexamples; `load` rejects changes to its digest or checker-source version and rejects malformed/invalid certificates even when a malicious editor recomputes the digest. The digest is an integrity checksum, not a signature or proof of provenance. Memory capacity and input grammar are bounded. The current research memory is for four named propositional atoms and implication/conjunction/disjunction/False only; it is not an unrestricted mathematical language, equation solver, general theorem prover, recurrent neural model, or proof of quantum advantage. No Lean kernel run is asserted here. Learned ranking and recurrent symbolic proof search do not change the underlying neural weights.

### Reproduce

From the repository root, with the established CPU dependencies and native artifact:

```sh
export PYTHONPATH="$PWD/src:$PWD/benchmarks:$PYTHONPATH"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_stem_verified_memory
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/stem_verified_memory_benchmark.py \
  --out benchmarks/stem-verified-memory-receipt.json \
  --memory-out benchmarks/data/stem-verified-memory.json
```

```python
from stem_verified_memory import VerifiedMemory, solve
from stem_theorem_profiles import heuristic
from stem_theorem_search import I, A
memory = VerifiedMemory.load('benchmarks/data/stem-verified-memory.json')
memory.prepare() # optional up-front index construction
result = solve(I('P', A('P', 'P')), rank=heuristic, memory=memory, cap=32)
# status is proved/refuted/abstain; explicit proof/counterexample, nodes,
# memory_hits, local_hits, and independently verified acceptance are returned.
```

Use the existing learned `stem_native_ranker_fresh.lazy_rank(native_model)[0]` as the callback to use the native hybrid/classical backend. `learn=False` is the default even when a memory object is supplied: inference never writes test answers back to persistent memory. Explicit `learn=True` is for development only. Save the memory after development with `.save(path)`, or reuse the training-only snapshot supplied here.

## Frozen evaluation

Source `164393113f130fb025f8f2312e7a29b3500d630f`; actual compiled ranker and both existing seed-261264 checkpoints pinned by receipt hashes. Memory acquisition uses only 260 historical training roots and three explicit small development counterexamples. The frozen persisted file has 628 records / 94,952 bytes; precompilation yields 9,260 ephemeral alpha variants. Snapshot construction/reload took 0.354 s and precompilation 0.514 s in this local run; not included in query timings and must be charged for one-shot workloads. Every indexed variant is independently tested. All 932 previously known canonical proposition classes (training, validation, tests, five prior fresh panels and prior negatives) are excluded from new positive/negative panels, as are all full canonical proposition roots in memory. Fresh positives are sampled via existing constructive families (120) and separate composition templates (120); they are selected only if a 2,048-node symbolic oracle proves them, so success proportions are conditional on this bounded provable synthetic panel, not general discovery accuracy. Test families/heldout goals are generated only after freezing training memory; no test writes. The three interleaved timing repeats share node caps but not learned rank caches between policies. An expanded visit is charged even when a valid memory entry supplies the subproof. Memory lookup and verification overhead is measured in wall time, not silently counted as zero compute.

| Method (128-node cap) | Verified / 240 | Expanded visits | Median aggregate s |
|---|---:|---:|---:|
| Fixed symbolic search | 231 | 6,013 | 0.0922 |
| Fixed symbolic + memory | 235 | 3,648 | 0.1468 |
| Closure symbolic search | 220 | 5,066 | 0.1531 |
| Closure symbolic + memory | 220 | 4,502 | 0.2346 |
| Native classical | 236 | 3,047 | 0.1697 |
| Native classical + recurrence alone | 236 | 2,957 | 0.1782 |
| Native classical + recurrent memory | 236 | 2,567 | 0.2579 |
| Native hybrid | 236 | 3,039 | 0.1762 |
| Native hybrid + recurrence alone | 236 | 2,949 | 0.1770 |
| Native hybrid + recurrent memory | 236 | 2,553 | 0.1962 |

At the 128-node cap the hybrid+memory arm saves 16.0% visits versus direct native hybrid, and classical+memory saves 15.75% versus direct native classical. Hybrid memory supplies 273 verified subproofs across 175 test goals; classical memory supplies 270 across 174. The wall-clock median remains worse than direct native hybrid and stronger symbolic alternatives, so the memory arm is not a speed promotion. At a tighter 16-node budget, hybrid+memory proves 229/240 versus direct hybrid 215/240 (2,032 versus 2,455 visits); classical+memory proves 229 versus 216 (2,024 versus 2,444 visits). Strongest symbolic+memory at that budget proves 215/240 (closure, 2,086 visits); fixed symbolic+memory proves 195. At 128 nodes, fixed symbolic+memory is only one proof behind both native memory arms and faster. The upper-cap outcome is not evidence that hybrid is broadly better than matched classical learned ranking. The receipt includes predeclared 16/32/64/128 sensitivity measurements; single-run sensitivity timing is not robust speed evidence.

Across all arms: all 48 independently verified false controls were refuted, and four separate nonconstructive classical-tautology controls correctly abstained; no false proof accepted. Nine focused unit tests cover full snapshot load, independent verification of all 9,260 alpha templates, reordered and weakened contexts, premise reduction with nested binders, strict typed acceptance, false counterexample attacks with recomputed hashes, proof tampering with recomputed hashes, checker-version mismatch, and frozen-memory abstention. The snapshot is reproducibly serializable with SHA256 `e2f7b42e20a41fc910a1df8267ea256ff823edd4b6d4fb8324d680de546623bc`.

## Next validation gates

Independent theorem families beyond this small propositional workload, proof-memory generalization to typed algebra/equation domains, authenticated external formal proof review, memory scaling with a real workload, and equal measured CPU/RAM/energy budgets remain outstanding. Recurrent proof reuse improves search-budget reliability in this bounded experiment; a demonstrated general-purpose mathematical breakthrough or a production speed claim would require those gates.
