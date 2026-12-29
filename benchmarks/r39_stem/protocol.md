# R39 frozen protocol: proof-driven learning and counterexample-guided search

R38 final is immutable. Use six actual matched common-warm R37 checkpoints
(17,355 parameters each, two panels × quantum/trig/product) as starting
weights. Compare uniform primitive replay and verifier-driven replay:
300 equal AdamW updates, batch32, same learning rate 0.0007, no checkpoint
selection, same forward/gradient architecture. All primitive prompts
from the R37 training corpus. Generate 48 distinct training-only shared
DAGs seed39001 with 24 inputs each. Every 50 steps, run current model
on these training DAGs; independent exact integer evaluator provides
counterexamples for wrong predicted words. Extract exact primitive
trace (independently audited bit-ripple labels), collect all primitive
queries on erroneous executions, and prioritize those with largest
model bit-loss. Sampling mixture 50% uniform and 50% proof-counterexample
queries, weighted by trace frequency × current bit NLL; if none use
uniform. Uniform arm receives same diagnostic workload (not used to
change sampling). Record trace/sample hashes, counts and actual weight
checkpoints. No heldout input or proof result enters training.

Fresh fixed heldout seed39002, 48 expression DAGs from six previously
untested combined topologies (root XOR, ADD/SUB cancellation, absorption,
balanced erasure, mixed fan-in, adversarial), three-bit four-variable
domains. 32 heldout prediction assignments per expression. Compare
exact-word accuracy, bit accuracy, NLL against starting checkpoint,
uniform replay and proof-driven replay, same number of updates and
parameters. Frozen acceptance: proof-driven replay must improve over
uniform on both quantum seeds and quantum must outperform both matched
models on both seeds for quantum-specific superiority. All behavior,
including regressions, reported.

R39 search: use separate fresh seed39003, 24 heldout DAG expressions,
complete grammar of cheaper candidates over descendants and constants.
Compare static R38 utility, raw learned TV, new proof-feedback
counterexample-guided selection, and strong exact-sample ranking
(initial 12 assignment evaluations), same pool and budgets.
Every rejected candidate verifier returns an actual witness. The new
route uses a bounded witness sieve: score candidates by learned TV
initially; on each failed full-domain proof, evaluate every still-live
candidate on exactly that single witness and discard mismatches;
choose lowest-cost candidate among the next 8 highest-probability
survivors (cost-first within learned confidence frontier). No full
label access before candidate verification. Iterate up to 3 or 10 proof
calls, preserve check receipts and count exact candidate-witness
evaluations independently; compare exact-sample route also with same
witness sieve, exposing full finite-domain cost. Exact proof required
for every admitted candidate. To assess attainable ceiling, run
independent complete-domain verification separately, outside proposal.
No claims of universal superiority based on bounded search.

Broader STEM transfer: fresh polynomial identities in Z[x,y,z] with
+,-,* and integer constants. Train no new polynomial labels. Generate
24 unseen symbolic algebra expressions from six algebraic families,
finite grammar candidates over descendants/constants including multiplication.
Neural proposal uses only modulo-8 input projection and learned addition
kernel composed by repeated addition to approximate multiplication (no
truth table labels in its prediction). Same exact polynomial verifier
proves equality by canonical integer coefficient expansion and independent
evaluation checks; unequal polynomials receive deterministic separating
integer point from degree-grid search. Include modular alias controls
(e.g. differences divisible by 8) and exact-sample comparator. Count
proof calls, candidate point evaluations, exact costs. Correctness is
symbolic polynomial equality, not just small-domain agreement; model
output still approximate. No physical quantum superiority claim.
