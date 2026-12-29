# R40 preregistered direct proof-gradient training

Freeze R39. Six actual R39 guarded-uniform checkpoints (matched 17,355
parameters, two seeds × quantum/trig/product) are the common experimental
starting weights per architecture. Previous proof-feedback replay and
calibration often harmed OOD word accuracy. R40 differentiates the exact
learned-DAG probability of an independently proved answer through
sum-product variable elimination and the entire analytic transformer.

Training-only seed40001: 48 generated DAG expressions; first 6 of each
family train (36), remaining 2 validate (12). Fresh untouched heldout
seed40002, 48 deeper topology DAGs, distinct expression identities.
Each attempted full-model update evaluates and backpropagates all 1,152
primitive training prompts (conditional a/b logits, no other answer
tokens), matched presentation count for both arms. Proof objective uses
an independent exact evaluator for 6 sampled training DAGs ×8 sampled
assignments, direct word likelihood with differentiable latent
correlations, plus fixed 0.25 primitive binary NLL anchor. Primitive
control optimizes binary NLL alone, receives same diagnostic graph work.
Both 18 attempts, AdamW LR0.00005, batch3 update guard (6 blocks).
Validation proof evaluator accepts only if exact-word hits do not
decline and NLL strictly improves; restore weights and optimizer
moments/step on rejected blocks. No heldout evaluation before selection.
Record same prompts, sampled training assignment indices, exact
gradient finite-difference and full logit-VJP checks, every candidate
accept/reject, actual model checkpoint binaries. Starting checkpoints
eligible. Quantum-specific superiority requires both quantum models
beat both matched controls on heldout exact-word accuracy and NLL.
Report all destructive learning and tradeoffs.

R40 also extends proof-guided symbolic discovery to univariate rational
functions and exact derivatives, with domain semantics over the
algebraic closure of Q. Polynomial coefficients and squarefree
exclusion polynomials certify exact rational value and original
undefined points. Use independent SymPy expression/derivative and
domain proof replay. No division-by-zero cancellation admitted.
Include rational alias controls (equal canceled rational expression
but different excluded points), derivative domain controls, and
finite-field projection aliases. Compare static R39 ranking,
monotone R39-style proof search and new witness-indexed/batched
portfolio at explicit proof-call budgets with exact symbolic control.
Only candidate generation/learned scoring sees expression syntax and
sample modular projections; full proof labels are independent and
not fed into training/selection except explicit counterexamples.
No general quantum speedup or unrestricted calculus claim.
