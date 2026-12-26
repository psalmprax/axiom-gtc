# Proof-oriented mathematics: representative bounded verification

The previous applied curriculum left abstract algebra, topology, real and
functional analysis, and formal logic untrained. This study adds those
domains using explicit finite or constructive certificates and independent
exact checkers. It does NOT establish general theorem proving, machine-
checked real analysis in Lean, abstract algebra over arbitrary structures,
or quantum superiority.

## Direct certificate model

Train the sparse-anchor quantum-hybrid and near-parameter-matched classical
causal Transformer on 1,500 examples (325 validation, 435 held-out),
20 epochs, two seeds. The model emits candidate verdicts and proof witnesses
from actual encoded objects:

- Abstract algebra: group tables of order five/six, cyclic and S3 with
  randomized labels; hold out base relabelings and corresponding mutated
  non-groups. Check associativity, identity and inverse; negative certificate
  may give a violating triple.
- Topology: finite open-set families on four points; verify inclusion of
  empty/full sets and closure under unions/intersections; witnesses identify
  a missing set.
- Formal logic: propositional formula AST in postfix notation, three Boolean
  variables, deeper heldout formula trees; exact truth table verifies
  tautologies, contradictions or both satisfying/falsifying witnesses.
- Elementary real analysis: constructive convergence of reciprocal,
  inverse-square and geometric positive tails. The model emits rule and
  arithmetic program for a sufficient integer N. The verifier proves the
  strict epsilon inequality at N plus monotonic decrease for all n≥N.
  This is a bounded implemented proof schema, not a general formal kernel.
- Functional analysis: finite linear functional on four coordinates with
  the ℓ1 norm. The bound M≥max|a_i| implies |a·x|≤M||x||1 by the triangle
  inequality. Held-out coefficient magnitudes exceed the training range.

Raw independently accepted certificates:

| Seed | Model | Groups /75 | Topologies /60 | Logic /150 | Convergence /90 | Norms /60 |
|---|---|---:|---:|---:|---:|---:|
| 261253 | Hybrid | 3 | 52 | 94 | 90 | 0 |
| 261253 | Classical | 4 | 52 | 89 | 90 | 0 |
| 261254 | Hybrid | 6 | 50 | 89 | 90 | 0 |
| 261254 | Classical | 6 | 48 | 85 | 90 | 0 |

Direct neural certificates are particularly weak on relabeled group tables
and out-of-range numbers. The verifier rejects invalid guesses, not merely
different canonical proof strings. Exact, bounded fallback reconstructs all
435 valid certificates but this is the conventional verifier/search doing
the work, not neural accuracy. Prompt-suggested counterexample prioritization
does not consistently improve witness checks (first hybrid group comparisons
5,457 vs fixed 5,450; second hybrid 5,445 vs 5,450).

## Learned compositional correction

A second small model learns the complete 114-cell vocabulary: all 100
decimal comparisons (less/equal/greater) and 14 Boolean gates (and, or,
implication, negation). Models generate the local decision table, which is
then applied by a deterministic host. The independent domain checkers are
not called during construction.

| Seed | Model | Local cells /114 | Epochs | Training s |
|---|---|---:|---:|---:|
| 261255 | Hybrid | 114 | 40 | 1.353 |
| 261255 | Classical | 114 | 40 | 0.839 |
| 261256 | Hybrid | 114 | 40 | 1.491 |
| 261256 | Classical | 114 | 50 | 1.171 |

Both model architectures and both seeds produce all 435 independently
verified certificates on the same held-out panel:

| Domain | Verified per model |
|---|---:|
| Finite abstract algebra | 75/75 |
| Finite topology | 60/60 |
| Propositional logic | 150/150 |
| Real-analysis convergence bounds | 90/90 |
| Finite-dimensional functional-analysis bounds | 60/60 |

Group associativity/equality, topology bitwise operations, formula truth
evaluation and integer maximum use the model-generated local decisions;
actual learned carry/product models compute the convergence thresholds
by multiplication, division and increment. Every candidate passes exact
verification. A larger functional-analysis input also returns the exact
sharp bound 999,999,999 by composing length and learned digit comparisons.
The task structure and the complete local primitive training table are
known; no hidden or unrestricted theorem class is solved. The classical
models match the quantum-hybrid's accuracy and run faster in training.

## Additional proof objects and maps

Using the same trained primitives, with no new local training:

- Propositional CNF with three/four variables: finite learned Boolean
  closure produces explicit resolution DAGs for 48/48 unsatisfiable
  cases (311 resolution steps in total per model), and valid satisfying
  assignments for 48/48 satisfiable cases. The independent proof checker
  checks parent indices, complementary pivots, exact resolvents and final
  empty clause; tampering is rejected.
- 64/64 finite group homomorphism cases with 32 positive maps and 32
  counterexamples, checked by preservation of multiplication.
- 64/64 finite topological continuity cases, 32 positive and 32 negative,
  checked by preimages of open sets. These finite maps may repeat kinds of
  examples; no claim about arbitrary continuous spaces.

All models evaluate the same deterministic panels. This counts verified
cases per model, not independent samples across model seeds. The bounded
resolution system is a restricted machine-checkable proof calculus, not
Lean or a general verified theorem prover.

## Encoded execution

The trained hybrid local-cell model is replayed on the latest selected
64-data/12-logical simulator (mask 619317511169). All 114 primitive outputs
match the native ideal model under both X1/Z3 and X5/Z3 fixed-weight data
injections with ideal syndrome; 17,328 recovery rounds per panel, 34,656
total. No real noisy extraction, hardware, logical gadget compilation,
or quantum compute/training advantage is established.

## Reproduce

Linux x86-64 CPU, Python 3.12, PyTorch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_proof_domains.py \
  --out /tmp/proof.json --checkpoint-dir /tmp/proof-checkpoints
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_proof_composition.py \
  --out /tmp/composed.json --checkpoint-dir /tmp/composed-checkpoints
```

All eight trained checkpoints, full receipts, independent checkers,
negative controls and tests are included. Previous benchmark/evidence
contracts and native QEC binaries are unchanged. Remaining scope:
unrestricted abstract algebra, ring/field/module theory, general topology
and homology, real and functional analysis of infinite-dimensional spaces,
measure theory, and formal theorem proving using an independently reviewed
proof kernel. No domain is declared mastered solely from these restricted
cases.
