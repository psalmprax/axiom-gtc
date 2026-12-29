# R38.2 shared candidate geometry / four-variable stress

Prior R38.1 small pool often excluded the obvious cross-branch reductions.
New fixed seed 3803101 generates 24 fresh expression DAGs (four of each of
the R38.1 six topologies), all four independent 3-bit variables, depth at
least eight before root suffix and fresh 4,096-assignment exact domain.
No ranker retraining; replay the six R38.1 weights. Full strictly cheaper
binary grammar over all expression descendants / 8 constants / variables,
no candidate truncation, all exact positives enumerated to define ceiling.
Each candidate independently verified by NumPy integer and bit-ripple
evaluators; all accepted candidates have exact proof receipts, rejected
candidates carry one counterexample. Proposal uses 12 random inputs,
heldout model prediction uses distinct 32; no exact label in neural score.

Geometry novelty: eliminate each operand-pair joint latent law once,
then contract all six candidate primitive kernels against it, rather than
repeat elimination for every candidate. Check shared results against
ordinary per-candidate exact elimination on 128 seeded candidates per
case per arm (or all if fewer), report matched wall time and complete
candidate count; no superiority claim vs exact symbolic arithmetic.
All six arms use same ranker feature budget and original class weights.
Compare raw TV, trained probability, trained utility and exact-sample
controls at first valid candidate within 1/3/5/10 checks. In addition
take all valid among the top 10 utility candidates (independent verifier),
choose cheapest, and compare learned inference to uniform mixture of
original and accepted equivalent representations. Exact verified equality
does not guarantee model or ensemble outputs are correct; report both.
Do not promote quantum-specific superiority unless both seed results beat
both matched controls under same proof budget.
