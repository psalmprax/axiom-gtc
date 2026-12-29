# R40 rational/calculus domain-preserving discovery protocol

Independent new seed40003, 24 univariate expression cases (four each
of six families): common-denominator addition, removable-singularity
cancellation, derivative of shifted square, derivative of self-quotient,
derivative of reciprocal, complex-hole quotient/adversarial derivative.
Exact semantics over algebraic closure of Q, not exclusively real x.
Derivative of a partial expression inherits the original domain.
Cost is unique arithmetic nodes plus weight two for each derivative
node (explicit proxy for derivative expansion, not physical runtime).
Generate strictly cheaper binary candidate grammar over all expression
descendants, constants -2,-1,0,1,2,3 and syntactic common denominator
and derivative-rule expansions; no exact label or polynomial
canonical form in candidate enumeration.

Exact rational proof: own Fraction polynomial cross arithmetic,
Euclidean GCD, squarefree excluded-domain polynomial; compare with
independent SymPy rational/derivative and domain construction on all
actual proof calls and positive ceiling candidates. Domain mismatches
produce exact integer or algebraic-quotient witnesses; algebraic
witness is irreducible rational polynomial, evaluating at its
residue class in Q[x]/f, not approximate complex root. Value mismatch
uses exact rational integer point. Independently exact AST Taylor-jet
evaluator checks the witness including derivative and undefined points.
Empty domain deliberately distinct from a defined value.

Neural proposal uses all six frozen R37 common checkpoints as in R39
for fair continuation. Only modulo-8 learned primitive distributions,
multiplication from repeated learned addition, division by stochastic
inversion of learned multiplication likelihood (normalize over proposed
quotient words; ambiguity retained), and formal derivative syntax
expansion (no simplification, no exact answer injection). Factor
elimination cap; overflow falls back to independent tree marginal
and is counted. Projection cannot see rational domain holes and is
deliberately adversarial. Same 12 integer proposal inputs; exact
rational sample distance is separate strong baseline.

Compare static R39 rank and typed monotone proof search at budgets3/10.
New witness cache shares exact Taylor-jet subexpressions across all
candidates for each returned witness. For each proof-feedback arm
compare every cached exact witness signature to naive independent
per-expression witness evaluation on a fixed first six cases (one per
family), time both at matched work. Record proof calls, witness
point-evaluations, minimum finite-pool certificates, domain mismatch
rejections, saved symbolic operation proxy. Same candidate pool and
proof-call ceilings; no claim of faster symbolic algebra generally.
Independently replay all accepted proofs and rejected witnesses.
