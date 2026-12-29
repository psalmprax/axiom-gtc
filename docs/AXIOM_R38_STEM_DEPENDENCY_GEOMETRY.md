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
