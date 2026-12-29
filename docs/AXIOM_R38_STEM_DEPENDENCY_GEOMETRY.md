# AXIOM R38 — proof-guided learned mathematical transformations

This research track extends the actual R37 hybrid checkpoints from
left-to-right chains to shared-intermediate expression graphs. No previous
checkpoint or research benchmark is modified. The three experiments
are bounded synthetic tests, not evidence that the hybrid model is an
unrestricted STEM reasoner or a physical quantum computer.

## Dependency geometry (R38)

Each unique operation node has one latent 3-bit word. An operation's
conditional distribution is learned entirely from the actual R37
checkpoint logits. For an expression DAG, the joint distribution is

    P(z | x) = product_i K_i(z_i | z_left(i), z_right(i)).

The factor-elimination engine sums out non-query variables, choosing
the next variable by scope size and enforcing a hard factor-entry
cap. Unlike independent child marginals, it does not duplicate
uncertainty when a shared node occurs in both branches. A small
independent explicit latent enumeration agrees to <1e-12; a deliberately
different independent-marginal approximation fails the correlated test.
These are stochastic conditional distributions, not coherent physical
amplitudes. The method is applicable beyond neural proposals but the
demonstrated domain is the six three-bit operators.

Frozen 48 fresh depth≥4 expression DAGs, distinct proposal/heldout
assignments, 1,536 heldout words and 4,608 bits per checkpoint. Exact
same R37 common-warm checkpoints, 17,355 parameters, no new model training.

| Panel/model | Tree word accuracy | DAG word accuracy | Tree bit accuracy | DAG bit accuracy |
|---|---:|---:|---:|---:|
| 0 quantum | 76.76% | 77.54% | 91.54% | 91.93% |
| 0 trig | 58.98% | 60.09% | 83.42% | 84.18% |
| 0 product | 84.70% | 86.20% | 93.51% | 94.01% |
| 1 quantum | 57.62% | 58.40% | 85.50% | 85.79% |
| 1 trig | 54.23% | 54.17% | 84.64% | 84.61% |
| 1 product | 56.51% | 56.71% | 84.46% | 84.59% |

NLL improves in all six arms; trig panel1 loses one exact word.
The quantum arm is not best on both seeds.

A grammar-only generator produced 2,304 lower-cost candidates. Two
separate finite integer and bit-ripple evaluators agreed on all 512
assignments for each expression/candidate. Exactly 63 candidates were
valid and 2,241 invalid, across 34 attainable cases. Every invalid
candidate has a recorded counterexample. No exact test answer enters
the model's proposal distances.

At verifier budget three, quantum-DAG proposal ranks accepted a valid
rewrite in all 34 attainable cases for both seeds; product also reaches
34 in seed0, 33 in seed1. Trig reaches 34/33. Size-only accepted 0/48,
random 2/48, exact-sample ranking 34/48. Exact sampled arithmetic
also saves more operations (95 vs quantum 77/78) because the learned
probability-distance route is not cost optimal. The operational advance
is that candidate proposals are verified, not intrinsic quantum advantage.

## R38.1: proof-trained ranker

Independent training set: 96 generated expression DAGs, 4,608
candidate transformations, 135 exact positives; a small deterministic
logistic ranker learns from proof-feedback labels and model-derived
distribution features. Six equally-sized full-batch rankers, 500
gradient steps, identical train/test assignments and fixed regularizer.
The six binary parameter checkpoints are retained. The model weights
remain the archived R37 17,355-parameter weights.

Fresh OOD set: 48 expressions from six different topology families,
2,304 candidates, 43 positives, 22 attainable. No OOD outputs or proof
labels enter ranker training. Neural proposals only see the expression
and learned probability distributions, structural costs, and the 12
proposal assignments. Exhaustive independent equivalence proof decides
admission; candidate costs count unique operation nodes. Learned utility
ranks by predicted proof success times operation savings.

| Panel/model | Raw TV accepted / saved ops (budget3) | Learned utility accepted / saved ops | Exact sampled accepted / saved ops |
|---|---:|---:|---:|
| 0 quantum | 22 / 88 | 22 / 111 | 22 / 111 |
| 0 trig | 22 / 85 | 22 / 111 | 22 / 111 |
| 0 product | 22 / 80 | 21 / 108 | 22 / 111 |
| 1 quantum | 22 / 94 | 22 / 107 | 22 / 111 |
| 1 trig | 22 / 97 | 22 / 107 | 22 / 111 |
| 1 product | 22 / 93 | 22 / 111 | 22 / 111 |

Quantum learned-utility savings improved by 26.1% and 13.8% over its
raw-distance route. Trig and product also improve, with one product
admission lost. A structural-only matched ranker accepted only 1/48.
The deterministic exact-sample control remains strongest overall.

After proof succeeds, evaluate the cheaper equivalent expression with
the same frozen neural kernel (not injecting exact answers). Quantum
heldout word accuracy improved 81.18→81.58% and 58.66→58.79% against
unsimplified inference. The trig/product controls show respectively
65.30→66.21%, 86.78→86.65%, 59.24→59.57%, and 52.28→55.79%.
The simplified model can be slightly worse even after equivalence has
been proved, because learned primitive probabilities are imperfect.
Quantum-specific superiority is not established.

## Reproduction

Run from the root with NumPy and existing R37 dependencies installed:

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r38_dependency_geometry.py --out /tmp/r38-results.json.gz
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r38_proof_ranker.py --out /tmp/r38-rankers

Frozen protocols, model SHA receipts, dataset hashes, per-candidate
proof outcomes/counterexamples, trained ranker binaries and metrics
are under `benchmarks/r38_stem`. The ranker binaries are not new
LLM weights. No default production route was changed.

## R38.2: four-variable stress, failure of universal learned ranking

The wider benchmark has 24 depth≥8-base expression DAGs with four
independent 3-bit variables (4,096 full-domain assignments), a complete
strictly cheaper binary candidate grammar of 3,750 candidates per case,
and 90,000 candidates total. Both integer and independent bit-ripple
evaluators agree on all 368,640,000 candidate input evaluations.
There are 202 true equivalences, 89,798 negatives with recorded
counterexample domain indices, and 16 cases containing a valid rewrite.
All R38.1 rankers are frozen; no training on the larger panel.

| Panel/model | Raw TV accepted / savings at budget3 | Learned utility accepted / savings | Learned probability accepted / savings |
|---|---:|---:|---:|
| 0 quantum | 16 / 58 | 15 / 80 | 16 / 42 |
| 0 trig | 16 / 69 | 10 / 54 | 15 / 37 |
| 0 product | 16 / 61 | **0 / 0** | 16 / 72 |
| 1 quantum | 15 / 61 | 10 / 52 | 16 / 63 |
| 1 trig | 16 / 65 | 15 / 76 | 16 / 59 |
| 1 product | 16 / 52 | 13 / 64 | 16 / 53 |

Exact-sample ranking accepts 15/16 at budget3, saving 76 operations;
when choosing the cheapest valid candidate among ten calls it saves 84 operations. The learned utility ranker
does not transfer reliably to the larger candidate distribution,
including a complete failure in the product arm seed0. Do not deploy
it as a default. Raw TV and learned probability are useful competing
routes; independently verified simplification is mandatory.

Quantum original/simplified/ensemble heldout word accuracy is
71.35%/71.22%/71.61% on seed0 and 57.68%/58.33%/58.72% on seed1.
The seed1 cheapest verified alternative among ten calls reaches 59.11%.
These are small, architecture-dependent gains, not universal.
Product seed0 still has stronger model-only word accuracy 81.64%;
its learned-utility ranker has no improvement because it finds no
rewrite. Trig seed1 exact-sample improvement 57.03→57.29%, while its
learned-utility and ensemble regress. Full metrics and all controls
are retained.

The initial shared candidate geometry eliminates each ordered
operand-pair joint once and contracts all six operation kernels.
Random matched 128-candidate slices agreed within 8.89e-16 but
had limited operand-pair reuse: five of six aggregate arm timings
were slower than per-candidate elimination (0.84–1.003× range).
This negative result motivated the next exact architectural correction.

## R38.3: cached joint geometry accelerates complete learned grammar search

Cache each single-node marginal; for every canonical unordered pair,
compute its exact joint law once, use the transpose for reversed
operand order, then reuse the six-operator contraction result.
The full ordered grammar contains repeated pairs and shared nodes,
so this avoids recomputing whole dependency graphs for every candidate.

Supplemental fixed six first family cases from the disclosed R38.2
panel, both seeds, all three residual types. Across the 36 cold
complete-grammar comparisons (3,750 candidates each; 135,000 total
candidate evaluations):

- **36/36 wins**, median **14.49×** speedup over separate exact
  per-candidate factor elimination (range 9.10–16.93×);
- aggregate 14.38× speedup, median 2.86× over the initial shared route;
- every candidate output, both shared routes, independently compared
  with separate factor elimination, maximum error 9.99e-16;
- same model logits, probability distributions, grammar, and proof
  semantics; no extra learned parameters or approximation.

This is a specific verified computational geometry optimization for
learned proposal inference, not physical quantum acceleration.
It generalizes across three residual architectures; exact sampled
symbolic arithmetic still wins many proof-search comparisons.
R38.3 is a disclosed posthoc architectural correction on the same
case families, not a fully blind benchmark.

Reproduce wider tests:

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r38_shared_geometry.py --out benchmarks/r38_stem
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r38_cached_geometry.py --out /tmp/r38-cached.json
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r38_stem_receipts.py

Six focused test functions pass, including repeated latent explicit
enumeration, ordinary tree equivalence, independent verifier and
counterexample, bounded refusal, shared-pair and cached-pair numerical
replay. Standalone receipt audit replayed all six checkpoint kernels and ranker hashes, all 443 positive proofs, and 3,284 deterministically sampled negative witnesses. No new
unrestricted STEM or quantum-specific superiority claim.
