# Formal theorem search with independent Lean kernel checking

The previous proof curriculum covered finite table and truth-table cases.
This study advances to constructive proof terms for unfamiliar combinations
of propositional theorem structures and general equational group proofs.
It uses both a learned quantum-hybrid action ranker and deterministic proof
search; they are separately evaluated. These experiments do not establish
general theorem proving or quantum speed/accuracy superiority.

## Independent kernel is now available

Installed the official [Lean 4.19.0 release](https://github.com/leanprover/lean4/releases/tag/v4.19.0)
in an isolated temporary environment. Lean reports commit
`6caaee842e94`, Linux x86-64 release. Archive SHA256:
`6fe3ce97a58f44e2b3567d455b994eacec5bfe9ae7774f2a573444480ba813fe`.
The external toolchain is not vendored into this project.

Every exported declaration was checked by Lean itself, with
`warningAsError` enabled and only the unused-variable linter disabled.
The independent audit also prints each theorem's axioms. A wrong-typed proof
and a proof containing `sorry` were rejected by Lean. No unfinished proofs,
new global axioms or unsafe declarations are allowed in the export.

## Constructive theorem challenge

The search language has implication, conjunction, disjunction and False.
Explicit proof terms include hypothesis, lambda, pair, injection, application,
projection, let, disjunction elimination, and False elimination. An
independent structural type checker validates every proof before export.
Premises and bound variables are explicit; no truth-table validity shortcut.
Positive test statements are constructive examples found by a higher-budget
reference search, not external math competition problems.

- Training: 260 statements from 11 template families; 1,670 encodable
  successful proof-action states.
- Validation: 65 disjoint statements from training template families.
- Held-out: 132 distinct statements from 12 withheld combinations, including
  nested conjunctions, chained implications, disjunction transport,
  implication application and contradiction elimination. Formula
  substitutions vary; no identical statement in training/validation.
- Negative controls: 48 classically invalid statements and 16 classical
  excluded-middle/Peirce instances not admitted by the constructive calculus.
- Both action models use the same successful-program traces, 12 epochs,
  1,260 optimizer steps, 18,692 hybrid / 18,679 classical parameters.
  The ranker only orders legal actions; the checker is independent.
  The node/depth caps, not proof soundness, limit completeness.

## Search results

| Method at node cap 128 | Held-out proved /132 | Expanded nodes | Active optimizer seconds |
|---|---:|---:|---:|
| Fixed deterministic | 126 | 3,165 | — |
| Structural deterministic order | 126 | 3,128 | — |
| Hybrid learned, seed 261260 | 112 | 4,243 | 14.88 |
| Classical learned, seed 261260 | 112 | 4,352 | 8.35 |
| Hybrid learned, seed 261261 | 112 | 4,099 | 15.91 |
| Classical learned, seed 261261 | 113 | 4,254 | 9.04 |
| Hybrid guarded, seed 261260 | 118 | 3,114 | same checkpoint |
| Classical guarded, seed 261260 | 119 | 3,297 | same checkpoint |
| Hybrid guarded, seed 261261 | 117 | 3,232 | same checkpoint |
| Classical guarded, seed 261261 | 121 | 3,048 | same checkpoint |

Guarded learned ordering keeps exact, False elimination and safe
structure-expansion priorities before neural scoring of non-invertible
alternatives. This improves the raw learned ranker but not the number of
proofs over the fixed deterministic baseline. Search latency is much higher
for learned action selection. The strong exact solution is an explicit
adaptive structural search: 126 at cap 128; escalate only unresolved
statements to cap 512, proving the remaining six. It proves all 132
constructive held-out statements with 5,201 node expansions across stages.
No negative control was proved even with escalation to cap 2,048.
Unproved negatives are not presented as mechanically proven non-theorems;
the independent classically false controls have truth counterexamples.

## General algebraic proofs, not finite tables

A deterministic equational rewrite generator produces 96 group equalities
on arbitrary carrier types using explicit universally quantified associative,
identity and inverse hypotheses. Symbolic words have base lengths 3, 5,
8 and 12; arbitrary inserted identities, cancellations and parenthesizations
give different expressions. Normalize via 3,592 explicit contextual
rewrites, check an independent reduced-word normal form, then export
congruence, transitivity and symmetry terms. This is general symbolic
group-equation verification within the stated word grammar, not a learned
group theorem prover.

Six additional explicit domain-bridge lemmas are checked by Lean:
general left cancellation, multiplication-preserving map composition,
continuity composition for arbitrary open-set predicates, and three
monotone natural-number cross-multiplied tail bounds for reciprocal,
square and geometric convergence certificates. The latter are formal
arithmetic inequalities, not a full Lean formalization of real analysis.

## Verification results

| Source | Lean declarations checked | Axiom-free |
|---|---:|---:|
| Fixed and learned propositional proof terms | 575 | 575 |
| Structural and guarded proof terms | 601 | 601 |
| Adaptive proof terms | 132 | 132 |
| General group rewrite proofs | 96 | 96 |
| Domain bridge lemmas | 6 | 6 |
| Total declarations | **1,410** | **1,410** |

Many propositional declarations are alternate proofs of the same 132
held-out statements; do not count them as independently discovered
theorems. Group source SHA256 is checked and the group proofs are independently
audited in small parallel Lean files. No theorem in these exports depends
on a global axiom.

Actual trained hybrid proof-action logits also replay unchanged on eight
sampled proof states under the latest selected 64-data/12-logical simulator
(mask 619317511169): 4,560 ideal-syndrome recoveries in each X1/Z3 and X5/Z3
panel (9,120 total), all eight action argmaxes and logits preserved.
Only one of the eight raw argmax actions matched the reference action
label; QEC stability does not fix proof proposal quality.

## Reproduction

Linux CPU with optional Torch 2.10.0+cpu, NumPy and Lean 4.19.0:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_theorem_search.py --out /tmp/theorem.json \
  --checkpoint-dir /tmp/theorem-checkpoints --lean-out /tmp/theorem.lean
python benchmarks/stem_lean_verify.py --lean lean \
  --files benchmarks/stem-theorem-proofs.lean \
  benchmarks/stem-theorem-guarded-proofs.lean \
  benchmarks/stem-theorem-adaptive-proofs.lean --out /tmp/lean-audit.json
python benchmarks/stem_lean_group_audit.py --lean lean \
  --group benchmarks/stem-group-formal-proofs.lean \
  --bridges benchmarks/stem-formal-domain-bridges.lean --out /tmp/group-audit.json
```

Receipts retain node budgets, validation curves, checkpoint digests, exact
kernel results and negative-control diagnostics. Source and prior benchmark
contracts are unchanged. The learned ranker still needs real improvement
on unfamiliar mathematical structures; next research should compare
permutation-invariant proof-state encodings, proof-action legality and
structural heuristics, cross-domain theorem libraries and genuinely
independent held-out formal benchmarks.
