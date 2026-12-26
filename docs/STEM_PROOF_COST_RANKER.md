# Repairing the learned theorem-action ranker

The previous positional neural ranker imitated a single successful action
per search state. Many legal alternatives can also prove the goal, and
different actions consume very different search budgets. Its input encoded
hypothesis positions and names, encouraging shortcuts. On the prior
132-theorem panel it proved 112 vs 126 for fixed symbolic search.

## Candidate-conditioned objective and structural invariance

For every distinct decision state in the successful training proof traces,
enumerate all legal actions; force each candidate as the first action and
run exact bounded proof search (96-node rollout, structural ordering).
Record success and measured expanded nodes. A rollout miss is **not**
logical impossibility. For a failed rollout use penalty cost 384. Train on
pairwise preferences between lower-cost and higher-cost candidates plus
log-cost regression; this does not treat the one gold action as the only
correct answer.

Candidate feature vector: action kind, formula shape, connective depth,
goal/context overlap, context length, shallow forward fact closure,
whether proposed children are already reachable, number of unresolved
children, and child complexity. No variable-name token, hypothesis-index
feature, hidden solution term, or rollout answer is supplied to inference.
The features are invariant to a permutation of hypotheses with the
corresponding selected candidate, and alpha-renaming of propositional
variables. Context multiset canonicalization explicitly minimizes a
signature over all 24 atom renamings.

The new hybrid is a lightweight learned scoring module, not a separately
trained full LLM: common MLP embedding, eight simulated circuit inputs,
native differentiable quantum feature function and linear score readout
(2,224 parameters); the corresponding classical scorer uses 2,225
parameters. Two seeds, 40 epochs, same candidate-pair supervision and
validation model selection. Safety-focused ordering preserves exact/False
and invertible structural rule priorities; non-invertible alternatives
are ranked by cost model. Compare a global learned ordering, original
structural heuristic, and a closure-feature deterministic heuristic.

## Three successive tests, no hidden substitution of benchmarks

1. Initial pilot: 811 exact-distinct training states, 2,172 forced rollouts
   (1,787 success), 1,796 preference pairs; validation 218 states, 413 pairs.
   Fresh 120 theorem statements from withheld template combinations.
2. Stronger split: remove alpha-equivalent and permuted-context states
   from training/validation, and exclude all canonical training states from
   validation. 529 training states, 1,444 rollouts (1,193 success), 1,261
   preference pairs; 121 validation states, 230 pairs. New 120 exact-distinct
   statements; 110 distinct up to alpha-renaming, zero alpha-overlap with
   original theorem training/validation/test, nine alpha overlaps with the
   first exploratory fresh panel. No identical prior statement.
3. Strict final panel: 120 alpha-distinct theorem shapes, zero alpha-overlap
   with the original training/validation/test or either of the first two
   fresh panels. No additional retraining, thresholds or test-based model
   selection. Same bounded constructive theorem language, not an external
   general mathematics competition.

Positive statements are generated from heldout constructive combinations
and admitted by a high-budget reference solver. Thus they are known
solvable in the bounded calculus, rather than a random sample of all
theorems. All comparisons use the same search depth and expanded-state
node limits; scoring overhead is measured separately in wall time.

## Observed results

### First pilot at 128-node cap

| Method | Proved /120 | Total expanded nodes |
|---|---:|---:|
| Fixed structural | 113 | 2,794 |
| Hybrid guarded seed 261264 | 117 | 1,297 |
| Hybrid guarded seed 261265 | 117 | 1,362 |
| Classical guarded seed 261264 | 119 | 1,069 |
| Classical guarded seed 261265 | 117 | 1,310 |

### Alpha-disjoint train/validation state correction, second panel

| Method | Proved at cap 32 | Proved at cap 128 | Nodes at cap 128 |
|---|---:|---:|---:|
| Fixed structural | 104 | 115 | 2,555 |
| Closure heuristic | 114 | 114 | 1,719 |
| Hybrid guarded seed 261264 | 120 | 120 | 1,046 |
| Hybrid guarded seed 261265 | 120 | 120 | 1,045 |
| Classical guarded seed 261264 | 120 | 120 | 1,063 |
| Classical guarded seed 261265 | 120 | 120 | 1,056 |

Both corrected hybrid seeds reduce expanded nodes by ~59% vs fixed
structural ordering on this panel, and all four models pass 64 negative
controls without a proof. The guarded classical scorer also solves
all cases, and uses less training time.

### Strict alpha-disjoint final panel at cap 128

| Method | Proved /120 | Expanded nodes | Cold search seconds |
|---|---:|---:|---:|
| Fixed structural | 113 | 2,503 | 0.022 |
| Closure heuristic | 111 | 2,214 | 0.059 |
| Old positional hybrid 261260, guarded | 108 | 2,551 | 0.254 |
| Old positional hybrid 261261, guarded | 107 | 2,600 | 0.279 |
| Corrected hybrid 261264 | 118 | 1,452 | 0.550 |
| Corrected hybrid 261265 | 118 | 1,429 | 0.496 |
| Corrected classical 261264 | 117 | 1,494 | 0.348 |
| Corrected classical 261265 | 117 | 1,437 | 0.293 |

The corrected hybrid does substantially better than its old guarded
positional counterpart on exactly the same statements: 10–11 additional
proofs and approximately 43–45% fewer expanded nodes. Compared with
the fixed structural baseline it proves five additional statements and
uses ~42% fewer nodes. Both hybrid seeds prove one more statement than
both classical seeds, with slightly fewer node expansions. This small
difference is encouraging but not sufficient evidence of quantum advantage;
the classical ranker trains and runs faster, and deterministic symbolic
search has far lower cold wall time. Do not equate search node reduction
with execution speed or computational cost reduction.

### Score reuse

Cache exact invariant candidate feature vectors in addition to the entire
proof state. Both arms share memoized structural computations; three
interleaved cold trials per model. The feature cache reduces computed
candidate scores by roughly 29–30%, and preserves all 120 solved cases;
one hybrid seed differs by one search node due to floating-point batching.
It does not consistently improve median wall time versus the state-cache
control, so no default promotion. Feature equivalence is a representation
optimization, not a claim of quantum acceleration.

### Independent Lean checking and QEC replay

Lean 4.19.0 kernel verifies all exported proof declarations with no axioms:
1,163 initial, 1,176 corrected, 694 strict, and 432 old-ranker comparison
proofs, total 3,465 declarations. Several are alternative proofs of the
same held-out statements; not 3,465 independent theorem discoveries.
An invalid proof and a `sorry` declaration are rejected in every audit.
The proof search remains bounded; no false proof accepted, and the 64
negative controls remain unproved. Existing benchmark contracts and
formal proof files are unchanged.

Sixteen candidate score vectors were replayed through the actual trained
hybrid circuit on selected 64-data/12-logical simulator mask 619317511169.
Both X1/Z3 and X5/Z3 fixed-weight panels completed 608 ideal-syndrome
recoveries each (1,216 total), with identical scalar scores. No physical
check extraction, quantum hardware, or physical speed claim.

## Reproduce

Linux CPU with optional Torch 2.10.0+cpu, NumPy, Lean 4.19.0:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_cost_ranker.py --canonical \
  --out /tmp/cost.json --checkpoint-dir /tmp/cost-checkpoints \
  --lean-out /tmp/cost-proofs.lean
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_cost_ranker_strict.py --receipt /tmp/cost.json \
  --out /tmp/strict.json --lean-out /tmp/strict-proofs.lean
python benchmarks/stem_lean_verify.py --lean lean \
  --files /tmp/cost-proofs.lean /tmp/strict-proofs.lean --out /tmp/lean.json
```

Receipts retain candidate-state counts, validation metrics, node-budget
profiles, exact checkpoint hashes, and independently verified proof
exports. Further work should improve native execution/structural feature
extraction, compare larger unrelated theorem families in a public
independent benchmark, and test generalization to richer mathematical
domains before any claim of quantum superiority.
