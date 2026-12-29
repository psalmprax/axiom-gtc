# R37 STEM: independent residual chart and learned primitive composition

## What was implemented

R36 found that exact discrete gauge periods of the selected quantum residual
were broken by the shared 64-wire feature plan. R37 tests an independent
learned affine chart (8x8 matrix + 8 biases) and 16 independent residual
angle offsets: 88 extra trainable parameters. Identity chart and copied
offsets reproduce actual archived R33 logits exactly at initialization.
The model remains the real two-block analytic Transformer. The full model
is optimized with the exact analytic VJP; no symbolic answer is added to
its input or logits. Finite-difference full-model directional gradient
checks on chart, input projection and base angle parameters have errors
1.01e-10, 2.42e-10, 7.15e-11 respectively.

The stronger architectural experiment uses the known expression syntax
to apply model-learned primitive probability kernels. A primitive
prediction is made by the model for three binary output positions. Their
probabilities define a normalized distribution on eight possible words.
The next operator's learned bit probabilities are averaged over every
possible intermediate word, not over a guessed intermediate argmax. For
more steps, multiply by learned row-stochastic 8x8 word transition
matrices. All primitive probabilities come exclusively from actual
checkpoint logits. No known answer table, rule solver or test label
enters this inference route. The bounded known grammar determines the
decomposition and possible latent words. This is a classical stochastic
composition of learned quantum-hybrid model predictions, not a physical
quantum operation or proof of globally correct STEM reasoning.

## Primary frozen benchmark

Three-bit words and six primitives: XOR, AND, OR, XNOR, modulo-8 addition
and modulo-8 subtraction. Single-operator truth-table examples are part
of training for all models. 8,832 training, 2,880 validation, 2,880 test,
1,326 wholly withheld operator-pair examples (six ordered pairs).
Global composite operand/bit tuple hashes separate train/test/validation
even across different operator pairs. The unseen pairs never occur in
training/validation. Split SHA256:
`2d75334a6d5c27391dd885729e88af694d7608f4331c0f9070a562c4677a130c`.
This evaluates compositional transfer of known primitives, not unseen
primitive mappings or general mathematical proof discovery.

Each arm has 1,200 full-model AdamW updates, batch 32, the same sampled
indices per seed, validation-only checkpoint selection. Actual archived
quantum/product/classical R33 residuals and near-parameter-matched
full classical GELU checkpoint are included. Secondary task-specific
residual selection from a common actual R6 source uses only training
answer-position gradients and an internal training fold. Exactly matched
split-chart arms each have 17,355 parameters; tied 17,267, expanded fully
classical 17,335. Archive sources are distinct prior-trained models,
so the common-warm-start arms control this confound.

| Direct model | unseen-pair accuracy seed 0 | seed 1 |
|---|---:|---:|
| R33 quantum, tied | 59.28% | 56.11% |
| R37 quantum, split | 60.41% | 56.56% |
| R37 classical trig, split | 62.22% | 56.18% |
| R37 product, split | **67.27%** | 58.37% |
| Full classical GELU | 56.64% | 55.96% |
| Common R6 quantum split | 62.52% | **59.80%** |
| Common R6 classical split | 60.18% | 58.67% |
| Common R6 product split | 63.80% | 59.28% |

All eight arms across both seeds ran fully. The independent split chart
improves paired tied quantum unseen classification modestly (1.13 and
0.45 percentage points), but does not beat the matched product-control.
Common warm-start quantum beats common classical accuracy on both seeds
but not the product-control on seed0, and conditional NLL is not
consistently better. Quantum-specific superiority fails the predeclared
acceptance criterion.

Classical ExtraTrees 64-tree character-position baseline 60.48%;
train-label majority baseline 48.57%. Separate deterministic
primitive-table learner (384 operator/input table entries learned solely
from the provided primitive training labels) composes exactly and scores
**100%**. It is not a neural model and its exact answers are not used in
any neural inference route.

## Secondary learned primitive route

The predeclared secondary experiment uses 1,152 primitive prompts only,
1,200 updates each, same fixed per-panel indices and checkpoint selection
by depth-two composed validation NLL. It follows initial model runs;
not entirely blind follow-up. Inference builds stochastic kernels from
model predictions and conditions known output vocabulary to a/b; direct
comparison below uses the same binary conditioning. No intermediate
answer is copied from the learned symbolic table.

| Model | unseen-pair composed seed 0 | seed 1 | direct same trained model seed 0 / 1 |
|---|---:|---:|---:|
| Quantum split | 91.25% | **90.27%** | 57.01% / 51.81% |
| Quantum tied | 96.46% | 89.67% | 57.92% / 53.24% |
| Classical split | 96.53% | 88.31% | 58.90% / 56.18% |
| Product split | **96.98%** | 89.22% | 56.86% / 54.15% |
| Full GELU | 92.76% | 84.92% | 55.66% / 54.15% |

The improvement from explicit learned-probability composition is large
across architectures. Quantum split is best on seed1 but not seed0;
quantum tied beats split on seed0. It is **not** evidence of
quantum-specific superiority or that the split-chart is universally better.
Primitive training and compositional inference differ from the primary
direct-composite curriculum. The same-model direct-vs-composed comparison
isolates the change in inference route at a fixed checkpoint.

## Unseen depth-three family test

Independent fresh synthetic panel: 5,184 24-character expressions,
216 ordered operator triples, 24 examples each, seed 37370.
No depth-three examples in any training or validation. No training or
selection on this panel; exact marginalization through the latent
distribution at both intermediate operations. Matched direct
binary-conditioned model evaluation on identical 24-token prompts.

| Model | depth3 composed seed 0 | seed 1 | direct same trained model seed 0 / 1 |
|---|---:|---:|---:|
| Quantum split | 86.73% | 87.15% | 52.70% / 52.47% |
| Quantum tied | 94.73% | **87.64%** | 50.81% / 52.93% |
| Classical split | **95.52%** | 86.88% | 50.33% / 51.50% |
| Product split | 95.18% | 87.13% | 52.16% / 51.20% |
| Full GELU | 90.07% | 82.85% | 53.41% / 49.32% |

All kernel rows normalize to 1; independent explicit 64-term
marginalization matches the vectorized transition calculation within
floating point tolerance. These are learned probability outputs and can
be wrong, unlike independently verified mathematical equivalences.
Single-run descriptive execution times (different semantics, concurrent
CPU workload): cached kernel evaluation plus marginalization is far
shorter than running the full transformer on all 5,184 prompts. Full
kernel construction and direct timing are recorded; no universal speedup.

## Reproducibility / limits

Protocols, receipts, 26 actual trained weight binaries (16 direct model
arms and 10 primitive composition arms), and exact SHA256 verification are
retained under `benchmarks/r37_stem/`. The standalone replay checks all
26 full validation/test/OOD receipts, per-family accuracies and NLL, with
zero discrepancy. Four focused tests pass. No old benchmark changes, no
production route or general discovery claim. Exact symbolic verification
is still the only route known here to return correct answers on all
recorded fixtures. Neural-compositional routing is the meaningful R37
improvement, not simply more qubits.

## Stronger identical-warm initialization composition controls

Additional exploratory follow-up controls for prior architecture/pretraining
differences: exactly the same R6 source within each panel, same number of
trainable parameters (17,355), same primitive-only optimizer schedule and
sample sequence, same 23 residual channels and exact zero residual
initialization. Train-only OMP selects individual geometry from the
primitive answer gradient, with equal search protocol over all three graphs
and identical 384/128 internal training split. No validation/test samples in
feature selection; heldout panels already disclosed from earlier experiments.

| Common-warm learned route | depth2 seed 0 | depth2 seed 1 | depth3 seed 0 | depth3 seed 1 |
|---|---:|---:|---:|---:|
| Quantum split | 96.68% | **90.20%** | 95.87% | **87.67%** |
| Classical trig split | 93.06% | 89.89% | 90.18% | 87.36% |
| Product-state split | **98.11%** | 88.08% | **97.07%** | 85.86% |

This is a narrow positive quantum-vs-trig accuracy observation on both
initializations but the product control wins seed0 at both depths, and the
quantum-vs-trig margin on seed1 is only 4/1,326 and 16/5,184 predictions.
A descriptive paired audit retains wins/losses: seed0 depth2 Q-vs-C
55 vs 7 discordant correct predictions, depth3 329 vs 34; seed1
77 vs 73 and 339 vs 323. Posthoc binomial p-values are not corrected for
family dependence or repeated comparisons, therefore not a new significance
or physical advantage claim. The preregistered quantum-specific criterion
remains unmet. This result is consistent with selecting the best structured
representation per workload instead of insisting on a quantum one.

Six added saved checkpoints plus depth3 receipts and full replay:
**32 actual trained checkpoints total**, all checkpoint hashes verified,
full validation/test/OOD NLL and per-family metrics reproduced with zero
discrepancy. No previous receipts changed.
