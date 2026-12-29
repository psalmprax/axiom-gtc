# R38.1 proof-trained proposal ranking on new expression families

The R38 first panel is completed and is not changed. Its budget-3
success saturates at 34 attainable cases, and exact-sample ranking
usually saves more operations. This follow-up tests whether learning
proof-feedback improves actual simplification, not model score inflation.

Train a small equal-size deterministic logistic ranker on a distinct seed
3803001 using two 48-expression replicas of the original six generation
families (96 total). Independently exhaust all 512 settings to label the
training candidates only. Heldout panel uses seed 3803002, 48 new
expressions, 8 of each of six different algebraic topologies:
cross-branch xor, modular difference, masked partition, union/intersection
partition, shared nonlinear expression, generic shared expression. Neither
their proof outcomes nor their heldout assignment answers are used to fit
or select a ranker. Grammar-only 48 candidate limit, same 12 proposal and
32 prediction assignments per expression. Retain all descendants, sample
binary grammar by cost; successful rewrite may not be in candidate pool.
Dataset and candidate identities frozen by source and receipt SHA.

All six actual frozen 17,355-parameter R37 checkpoints, identical
training and test datasets. Features from learned distributions:
mean/max/min/std TV, fraction argmax agreement, distribution entropy
difference, candidate/original operation counts, cost reduction,
relative reduction, depth difference, candidate leaf indicator.
Logistic ranking parameters trained with standardized features, balanced
binary cross-entropy, 500 full-batch gradient steps, fixed 0.1 learning
rate and ridge 0.01. No validation selection, no test adaptation.
Compare probability-only and expected utility (probability times
saved operations); compare frozen raw TV, exact-sample route, random,
size, and structural-only ranker trained on same proof labels with
remaining probability features zeroed. All proof acceptance requires
independent exhaustive verification across all 512 assignments. At
budgets 1,3,5,10, use first valid rewrite. Also report separately budget3
best verified saving among three candidates (not early stopping).
No use of exact outputs by learned routes except training candidate
equivalence labels. Verify trained ranker binary reload.

Verified inference: after selecting at budget3, evaluate accepted
simplification using same learned kernel on 32 heldout settings;
if no accepted rewrite retain original. Verify only equivalence
of expressions, never inject exact answer into neural output. Compare
same checkpoint original vs simplified word/bit metrics, NLL, and
semantic operation cost; run exact-sample proof assistance as stronger
independent comparison, not model-only. Quantify ranker quality at
budget3 (accepted count then total savings) and report all negative
controls. Quantum superiority requires both Q seeds beat both matched
models on accepted/saved and word accuracy with identical verifier
budget; not a claim of physical quantum advantage.
