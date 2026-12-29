# R40 — direct proof gradients and domain-preserving rational calculus

R38/R39 are frozen and all previous source and benchmark files remain
byte-identical. Two substantive new capabilities: exact reverse
differentiation of a learned shared-latent expression DAG all the way
through the existing hybrid transformer, and typed proof-guided rational
calculus over the algebraic closure of Q. Neither establishes physical
quantum acceleration or unrestricted mathematical discovery.

## 1. Direct proof-likelihood gradient

R39 counterexample trace replay optimized individual primitive queries,
which could damage composition. R40 computes the gradient of an
independently proven final word directly through the learned latent
geometry. For each operation node, (K_o(z|a,b)) is a learned
row-stochastic probability kernel from actual model logits. For a
DAG with shared subexpressions, the joint law is a product of the
conditional factors, using one latent word per unique internal node.
Elimination multiplies factors and sums out latent variables. The new
reverse tape differentiates each exact join and marginalization, then
scatters cotangents into the original kernel entries. No exact answer
enters inference; independently verified word labels define the loss.

The derivative of the Bernoulli-product word law w.r.t. primitive logit
differences is exact. The opt-in `ProofVJPTransformer` subclass
backpropagates those cotangents through the entire model; historic
R33 transformer file and default behavior remain unchanged.
Independent finite differences check both general shared-latent
and repeated-operand diagonal gradients. Full transformer cotangent
VJP agrees with finite differences to max **8.51e-11** across all six
archived starting models.

Matched experiment: actual R39 guarded-uniform checkpoints (17,355
parameters each), 18 attempted full-model steps, all 1,152 primitive
prompts per step (20,736 presentations per arm); direct proof loss
on 6 training DAGs ×8 sampled assignments plus 0.25 primitive binary
NLL anchor vs primitive binary NLL alone. Both arms compute the same
diagnostic graph workload. Training, validation, heldout expression
identities disjoint. After every three attempted updates, accept if
validation exact-word hits do not decrease and word NLL strictly
improves; otherwise restore model and AdamW moment/step state.

Fresh heldout panel of 48 deeper topology DAGs, 1,536 words,
4,608 bits per checkpoint:

| Seed/model | Start word accuracy | Primitive guarded | Proof-gradient guarded | Accepted steps primitive/proof |
|---|---:|---:|---:|---:|
| 0 quantum | 82.42% | 82.94% | 81.90% | 18 / 12 |
| 0 trig | 66.02% | 68.03% | 67.64% | 18 / 18 |
| 0 product | 97.07% | **100.00%** | **100.00%** | 18 / 18 |
| 1 quantum | 54.88% | 52.86% | 55.08% | 3 / 12 |
| 1 trig | 51.69% | 51.69% | 53.32% | 0 / 6 |
| 1 product | 54.75% | 41.80% | 43.42% | 18 / 9 |

Both product seed0 variants achieve exactly 1,536/1,536 words
and 4,608/4,608 bits, a strong control against a quantum-specific
advantage claim. Their NLLs remain nonzero (0.0925 primitive,
0.1050 proof), so predictive uncertainty still exists.
Direct proof gradients improve NLL versus start in all six arms,
and improve quantum/trig seed1 exact words against uniform primitive
training, but seed0 quantum and seed1 product word accuracy regress.
Proof-guided validation does not guarantee OOD improvement.
Quantum-specific superiority is expressly **not established**.

Twelve actual new derivative checkpoint binaries, gradient diagnostics,
receipt and sample hashes are retained. The standalone checkpoint replay
reproduces all heldout word/bit counts and NLL exactly
(max discrepancy 0).

## 2. Domain-preserving rational function and derivative proofs

A rational expression is represented by (N,D,E), canonical rational
numerator/denominator and squarefree monic polynomial E whose roots
are excluded from the expression's original domain. The domain
is the complement of E's roots over the algebraic closure of Q.
Zero E means empty domain. Division inherits both operand exclusions
and also excludes every zero of the reduced denominator operand's
numerator. Derivatives preserve original domain and use the exact
quotient rule. Canonical numerator/denominator use Fraction arithmetic
and Euclidean polynomial GCD. This avoids silently filling removable
singularities when simplifying.

For example, (x²-1)/(x-1) has the same reduced rational value as x+1
but is not the same *partial function*: x=1 is excluded only on the
original expression. Derivative of (x+3)/(x+3) is zero except at -3,
not the everywhere-defined constant zero. Even excluded non-rational
complex roots are preserved: (x²+1)/(x²+1) is not identical to the
constant one over this domain.

Numerator, denominator and exclusion representations are checked by
an independent SymPy expression/derivative and squarefree-domain
implementation. Domain disagreement returns exact integer or
algebraic quotient witness represented by an irreducible rational
polynomial f; evaluate at residue class x in Q[x]/f, not at an
approximate root. A separate exact AST Taylor-jet evaluator uses field
arithmetic and direct derivatives (including undefined points). Every
accepted proof and rejected concrete witness has an exact certificate;
a hard empty-domain check and polynomial arithmetic control are tested.

## 3. Learned rational/calculus proposal search

Fresh 24 rational/derivative expressions in six families, 11,734
strictly lower-cost syntax candidates, 56 exact equivalents and 306
canceled-value domain aliases. Only 12 cases contain an attainable
valid lower-cost candidate. Cost counts unique arithmetic operations
and weight 2 per derivative node; this is a symbolic-cost proxy,
not physical runtime.

All six frozen matched R37 checkpoints propose via modulo-8 learned
kernels, repeated learned addition for multiplication, stochastic
inversion of learned multiplication for division, and formal
unsimplified derivative syntax. No exact rational proof labels in
learned scoring. A modulo-8 projection cannot establish domain
equality, and the proof verifier is mandatory. The exact-sample
rational ranking is a stronger non-neural control.

R39 static ranking vs R40 typed monotone proof-guided search:

| Seed/model | Static budget3 accepted / saved ops | Monotone budget3 accepted / saved ops | Monotone budget10 accepted / saved ops / proved minima |
|---|---:|---:|---:|
| 0 quantum | 2 / 3 | 12 / 16 | 12 / 20 / 12 |
| 0 trig | 4 / 7 | 12 / 16 | 12 / 20 / 12 |
| 0 product | 8 / 12 | 12 / 16 | 12 / 20 / 12 |
| 1 quantum | 8 / 12 | 12 / 16 | 12 / 20 / 12 |
| 1 trig | 8 / 12 | 12 / 16 | 12 / 20 / 12 |
| 1 product | 8 / 12 | 12 / 16 | 12 / 20 / 12 |
| Exact sample control | 10 / 16 | 12 / 20 | 12 / 20 / 12 |

At budget10 quantum seed0 static 200 full proof calls → monotone 63,
seed1 173→60; all 12 attainable cases get exact pool-minimum
certificates. At budget3 Q0 savings 3→16 (+433%), admissions 2→12.
This is meaningful proof-assisted quality improvement, not evidence
of a uniquely quantum residual. All six models tie at budget10.
Witness filtering does extra exact work, counted in receipts, and
the exact-sample route reaches all 12 minima too.
Zero factor fallback was needed on these learned proposal fixtures.

Point-local Taylor-jet caching shares exact subexpression evaluation
across candidates for each actual counterexample. Compare cached vs
naive per-candidate exact signatures on one fixed case per family,
six model arms plus exact-sample control. **42/42** matched workload
wins, **2.83× aggregate / 2.59× median**, exact equality on all
19,033 candidate signatures. These wall times compare only the same
witness-evaluation work, not total full search or SymPy speed.
This is an exact, reusable typed proof/search architecture.

## Reproduction

From repo root, NumPy/SciPy plus existing R37 dependencies and SymPy:

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r40_proof_gradient.py --out /tmp/r40 --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r40_proof_gradient.py --out /tmp/r40 --panels 1
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r40_rational_discovery.py --out /tmp/r40-rational.json.gz
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r40_training_receipts.py
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r40_rational_receipts.py

Seven focused tests pass: exact shared-latent and diagonal proof
gradient, rational cancellation, algebraic complex witness, derivative
domain/value, Taylor-jet cache equality, empty-domain control.
Standalone receipt audit replays 672 typed searches, 299 accepted incumbent proofs, 2,217 rejected witnesses, 167,650 exact witness-sieve evaluations, 134 minimum-pool certificates, 411 canceled-value alias rejections, 1,078 domain mismatch rejections and 903 algebraic witnesses. No production route or earlier benchmark changed. Bounded exact
rational/calculus proofs are rigorous within declared grammar/domain;
not a claim of arbitrary mathematical or physical discovery.
