# R38 preregistered neural proposal / exact verification experiment

Frozen before executing any R38 benchmark. Six actual R37 identical-warm
17,355-parameter common-composition checkpoints: quantum, classical trig,
product; two panels. All earlier R37 labels and benchmarks unchanged.
No neural answer table, verifier result or exact expression value in the
learned scoring path. A stronger, explicitly labeled exact-sample
non-neural control evaluates the same sample assignments.

Fresh generated depth >=4 DAG expressions over three independent 3-bit
variables and six R37 primitives; shared subexpressions create correlated
intermediates not present in R37 chain tests. Generate 48 DAG expressions
by seed 3802901, 8 of each of six families (three planted reductions and
three adversarial controls). These are artificial algebraic expression
families, not a random population of scientific equations. Generate 32
fresh heldout assignments per expression independently of 12 candidate
proposal sample assignments; labels used only for metrics/verification.
The entire finite domain has 512 assignments.

Compare learned independent-marginal (R37-style) and dependency-aware
factor-elimination routes on heldout bit accuracy, exact-word accuracy,
and NLL. Factor elimination must agree with slow complete latent
enumeration for small sanity tests; refuse bounded overflow.
Use frozen checkpoint logits to build each primitive word kernel
(no retraining or test adaptation). A subsequent training experiment,
if any, separately discloses its protocol. All six matched checkpoints
are evaluated with identical generated inputs and candidate sets.

Generate a finite grammar-only pool of strictly cheaper transformations
(root replacement with descendants/constants, binary operations on
descendants/constants). Limit to 48 candidates per expression using
fixed seeded sampling stratified by cost, no labels in candidate
enumeration. Propose candidates by mean sampled total variation distance
between checkpoint-derived distributions, then size, then stable ID.
Compare same candidate pool, same 12 assignments, same verifier-call
budgets 1/3/5/10 against matched classical/product, independent-marginal,
structural-size, random, and exact-sample non-neural rankers. Independent
finite-domain exhaustive verifier accepts only exact equivalence across
all 512 settings, records counterexamples for rejected candidates.
Candidate choice stops at first accepted lower-cost candidate.
Also enumerate all pool labels once to establish the attainable ceiling
and false positives for each budget. No model score certifies correctness.
Quantum advantage requires quantum dependency route to beat both
matched model controls at budget3 in both seeds without regressions
against independent marginal; exact-sample control and total work reported
regardless. Better than R37 means improved heldout word/bit metrics
on both panels and/or better verified rewrite yield; not a claim of
general LLM capability or quantum speedup.
