# R39.3 proof-graph likelihood calibration, non-destructive learned layer

The earlier proof-trace model updates can degrade unseen reasoning, even
with matched optimizer budgets. Rather than alter all 17,355 frozen
parameters, learn six real inverse-temperature log-scales (one per
primitive) directly from independently checked expression likelihood.
For each learned primitive output bit, multiply its preexisting log-odds
by exp(scale[operator]), then build the stochastic word kernel from
the calibrated Bernoulli probabilities. No primitive truth table or
exact downstream answer enters inference. Both matched methods use
six parameters, bounded scales [-1,3], 12 cyclic coordinate sweeps
with step schedule [0.5]*4+[0.25]*4+[0.125]*4; per coordinate try
both directions and retain strict objective reduction. Exactly
145 objective calls including initial baseline. No heldout selection.

Compare primitive-only training NLL (complete original R37 training
primitive labels) against proof-graph NLL on 18 independent generated
training expression DAGs (three per family, 16 inputs each, seed39009)
with exact word labels independently checked by integer/ripple
evaluators. Each new calibrated kernel is evaluated on fresh heldout
48-DAG seed39010, 32 inputs each. No heldout labels affect fitting.
Same six archived model weights, identical parameter budget and
coordinate search; report elapsed objective time (graph objective
costs more). Baseline uncalibrated, primitive-calibrated and proof-
graph-calibrated are compared on word accuracy, bit accuracy, word NLL.
Retain twelve calibration binaries, actual learned scales, objective
traces, hashes and independent replay. Quantum-specific superiority
still requires both seeds beat both matched controls, not assumed.
