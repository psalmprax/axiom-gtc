# R37 STEM primitive-composition transfer protocol (frozen prior to runs)
Baseline Git tree 8653d273ed7ca78b865bb7e7e870530da29f13e6.

Hypothesis: R36 showed exact residual phase gauges are broken by the shared base
angles. A learned residual coordinate map with independent offsets removes that
coupling and preserves archived logits initially. This is a geometric
parameterization, not a physical quantum speedup; the learned residual receives
only the transformer's eight hidden values and its learned parameters.

Data: synthetic 3-bit words, bitwise XOR/AND/OR/XNOR, addition and subtraction
modulo 8. Fixed 18-character prompt (a/b are binary symbols): "aba x bba a abb c "
means query bit c (high-to-low c/d/e) of the left-associated expression.
Operator tokens x/a/o/n/p/s; i returns first operand, only for primitive
examples. All primitive truth-table training examples are supplied for each
operator with i as second op and constant 000; this is intentional exposure to
primitives, not composite test prompts. Composite heldout ordered pairs:
(x,a),(a,o),(o,n),(n,p),(p,s),(s,x), every operator seen in other compositions.
The 3-word/bit tuples are assigned to global train/validation/test bins by
SHA256("R37-TUPLE:"+comma-separated tuple) mod 100 (70/15/15). Within every
admitted operator-pair sample up to 256 training and 96 each validation/test
using deterministic seed 37011. Heldout paired families use every tuple in
the test bin; no composite tuple shared with train or validation. Verify
disjointness, answer position and prompt grammar. Exact rule implementation and
independent string-parser verification; no primitive calculator or lookup
inference is given to neural arms.

Two fixed archived R33 panels. Full-model AdamW (lr=.0015 cosine to .25,
batch 32, 1200 updates, shuffle full training rows, identical index sequence
per panel). Validation NLL every 200 updates chooses checkpoint; test and
unseen composition families only on chosen checkpoint. Report NLL, perplexity,
accuracy, per-family and macro accuracy, binary-balanced accuracy, training
seconds and checkpoint hashes, exact reloaded logits. Actual archived quantum
tied vs independent affine chart+offset (88 extra learned parameters) paired
from the same checkpoint; archived classical-trig and product residuals receive
the same 88 parameters (identical model count, distinct original pretraining).
Warm fully classical GELU control expanded close to matched parameter count
with zero output columns to preserve its own starting logits. Report all.
No admission of quantum specificity unless superior to matched classical and
product controls on both seeds and OOD family macro accuracy.

Secondary same-warm-start arms: actual archived R6 wide-phase checkpoint,
train-only residual dictionary (three preexisting R33 graphs, 512 train answer
positions, 384 fit /128 internal fold, 23 selected using OMP residual gradient
matching). Quantum/classical/product use the same split chart and same
initial zero residual weights (exact initial full logits). Compare with
archived controls; model selection uses validation only. Run these with the
same schedule if budget allows; clearly mark any incomplete runs.

Classical controls: train-only primitive-table learner extracts atomic
operations from training primitive prompts (not the rule implementation);
composes independently for test. This is an explicit symbolic/learned-table
route, not a neural model. Baseline majority and a classical supervised
ExtraTrees classifier on character positions only, same training examples,
no target-derived features, fixed 64 trees, report train time and all metrics;
different compute budget reported rather than claiming equality.
Exact-model VJP finite-difference tests for new parameters and ordinary
activation gradients, independent parser for all labels. Synthetic benchmark,
not a demonstrated universal STEM reasoning advantage. No frozen prior
benchmark/default changes and no external push.
