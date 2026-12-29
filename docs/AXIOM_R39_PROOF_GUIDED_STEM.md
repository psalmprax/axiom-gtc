# R39 — proof-driven algebraic discovery and model learning

R38 is frozen. R39 tests whether exact verifier feedback can guide
search and model learning rather than simply check outputs after the
fact. Strongest result: a monotone bounded proof-guided search that
keeps its verified incumbent and can certify minimum cost in a finite
candidate pool. This is general algorithmic architecture, not proof
of physical quantum advantage or general STEM intelligence.

## 1. Actual model learning: primary high-LR attempt

Six actual R37 common-warm checkpoints, 17,355 matched parameters each,
two seeds × quantum/trigonometric/product controls. Each arm ran 300
full-model AdamW updates (9,600 target presentations), with either
uniform primitive replay or 50% uniform/50% verifier-guided failed
trace sampling. An independent exact bitwise evaluator identifies
incorrect training executions; each erroneous execution contributes
primitive queries weighted by the model's current bit loss. Training
and heldout expressions are disjoint, no heldout labels feed gradients.
Six initial checkpoints, twelve genuine new trained weight binaries
and training receipts retained.

| Seed/architecture | Starting heldout word accuracy | Uniform | Proof-feedback |
|---|---:|---:|---:|
| 0 quantum | 78.06% | 72.20% | 70.44% |
| 0 trig | 62.83% | 58.66% | 53.78% |
| 0 product | 82.36% | 74.22% | 68.95% |
| 1 quantum | 53.65% | 49.93% | 56.97% |
| 1 trig | 52.67% | 52.54% | 54.88% |
| 1 product | 45.77% | 56.05% | 32.23% |

**Failure of universal learned improvement:** feedback damages several
models and even seed1 quantum improves word accuracy at worse NLL than
uniform. Do not promote this training recipe.

## 2. Guarded rollback model learning

R39.1 starts again from immutable archives with a lower LR, attempts
the same 300 updates, and evaluates a distinct training-only validation
fold after every 25 updates. Accept only if validation exact-word
accuracy does not decrease and word-distribution NLL strictly improves.
Rejected blocks restore model weights, optimizer moments and step.
The fresh heldout panel is evaluated only after selection; all twelve
derivative binaries retained, including exact unchanged archives where
no proposal was accepted.

| Seed/model | Start | Uniform guarded | Feedback guarded | Accepted updates uniform/feedback |
|---|---:|---:|---:|---:|
| 0 quantum | 77.86% | 84.05% | 77.86% | 75 / 0 |
| 0 trig | 64.84% | 65.82% | 64.84% | 75 / 0 |
| 0 product | 80.34% | **96.88%** | 80.34% | 125 / 0 |
| 1 quantum | 50.07% | 50.39% | 52.08% | 50 / 25 |
| 1 trig | 52.93% | 49.87% | 52.73% | 25 / 25 |
| 1 product | 46.74% | 55.86% | 55.47% | 50 / 25 |

Guarded validation prevents destructive changes to seed0 feedback arms;
it cannot guarantee generalization. Uniform guarded product seed0
is the clearest positive learned-model result, and superiority of
quantum-specific training is falsified on this panel.

## 3. Direct proof-graph likelihood calibration

R39.3 learns six operator-wise log inverse-temperatures on otherwise
frozen checkpoint logits. Coordinate search has exactly 145 objective
evaluations and identical six-parameter budgets; compare original
primitive-label NLL and independent proof-graph word NLL on a separate
18-DAG training panel, then evaluate on fresh 48-DAG holdout. This
directly optimizes an observed proof outcome without modifying the
full model. Twelve actual calibration parameter binaries saved.

| Seed/model | Start word accuracy | Primitive calibration | Proof-graph calibration |
|---|---:|---:|---:|
| 0 quantum | 73.57% | 73.96% | 73.63% |
| 0 trig | 60.55% | 59.57% | 59.90% |
| 0 product | 79.56% | 79.62% | 79.56% |
| 1 quantum | 50.78% | 50.85% | 49.93% |
| 1 trig | 53.19% | 52.54% | 52.08% |
| 1 product | 45.96% | 42.25% | 40.36% |

Graph calibration lowers NLL against starting models in all six arms,
but word accuracy can decline and primitive calibration is usually
competitive or stronger. The graph objective has higher measured cost
than primitive optimization. No universal model improvement is claimed.

## 4. Proof-driven finite arithmetic discovery

Primary R39 witness search: on 24 fresh 4-variable, 3-bit expression
DAGs, the complete cheaper candidate grammar contains 81,864
candidates, 1,013 true equivalents, and 17 attainable cases. A failed
full-domain proof returns one concrete counterexample. Evaluate
remaining candidates on that input, removing exact mismatches.
A cost-first frontier helps budget10 aggregate savings but loses
admissions at budget3. Example quantum seed0 raw TV vs feedback:
17→14 valid at budget3, 17→17 at budget10, savings71→115; seed1
17→13 at budget3, 17→17 at budget10, savings111→115.
The old R38 utility ranker continues to fail on large pools.
The strong exact-sample ranking saves124 operations at budget3.
Exact sample and witness point evaluations are not free.

## 5. Beyond small finite truth tables: integer polynomial identities

An independent symbolic algebra verifier canonicalizes exact integer
polynomial coefficients in three variables, then independently tests
an explicit degree-bounded Cartesian grid. Since a polynomial with
individual degrees at most d_i cannot vanish on a grid of d_i+1
distinct values per axis unless identically zero, this certifies
global polynomial equality (with a hard grid cap, not sample-based
probability). Counterexamples give actual separating integer inputs.

The frozen hybrid model proposes candidates using only modulo-8
projections and a learned repeated-addition multiplication kernel;
it does not receive polynomial coefficient labels or the verifier's
answer. Original 24 expression families use 23,408 lower-cost
candidates, with 301 exact equivalences, 442 modular aliases that
are false over integers, and 16 attainable cases. Every true
coefficient-equivalent and every alias is checked by exact grid
verification. Witness feedback at budget10 recovers all 16 attainable
cases on all six models. Q seed0 saves64 vs raw43 and 52 vs109 full
proof calls; Q seed1 saves66 vs raw36 and 54 vs118 calls.
However, extra exact witness evaluations are 20,504/20,526.
Exact-sample control saves70 and remains stronger. This is a genuine
extension of proof scope from finite words to unbounded integer
polynomial equality, not unrestricted experimental science, calculus,
or proof of new mathematical theorems.

## 6. Monotone verified-incumbent discovery (R39.2)

The chief new architecture fixes the initial CEGIS admission regression.
Before any proof success, preserve the static ranking exactly while
removing candidates disproved by witnesses. This cannot increase
the number of full proof calls to first success: no genuinely valid
candidate is removed. Once a candidate passes, retain it as an
incumbent and search strictly cheaper survivors. Upon failed proof,
remove every candidate inconsistent with the actual witness. Stop
at proof-call limit, or certify minimum cost in the finite pool
if no cheaper survivors remain. A budget-expired result is still
the last verified incumbent. No hypothesis is accepted without proof.

New independent panel: 24 finite DAGs / 81,864 candidates (16
attainable) and 24 integer polynomial cases / 24,086 candidates
(16 attainable). Both six model arms and exact-sample controls.
All 672 matched per-case/budget comparisons satisfy acceptance and
savings monotonicity against static ranking; zero false admissions.

| Domain / model | Static budget3 accepted / saved ops | Monotone budget3 accepted / saved ops | Monotone budget10 accepted / saved ops / proved minima |
|---|---:|---:|---:|
| Finite Q0 | 15 / 65 | 16 / 117 | 16 / 119 / 15 |
| Finite trig0 | 13 / 56 | 16 / 116 | 16 / 119 / 15 |
| Finite product0 | 16 / 91 | 16 / 116 | 16 / 119 / 15 |
| Finite Q1 | 16 / 104 | 16 / 116 | 16 / 119 / 15 |
| Finite trig1 | 16 / 79 | 16 / 116 | 16 / 119 / 15 |
| Finite product1 | 16 / 60 | 16 / 116 | 16 / 119 / 15 |
| Polynomial Q0 | 13 / 24 | 16 / 48 | 16 / 68 / 16 |
| Polynomial trig0 | 10 / 10 | 16 / 45 | 16 / 68 / 16 |
| Polynomial product0 | 11 / 11 | 14 / 23 | 16 / 68 / 16 |
| Polynomial Q1 | 13 / 27 | 16 / 48 | 16 / 68 / 16 |
| Polynomial trig1 | 15 / 43 | 16 / 48 | 16 / 68 / 16 |
| Polynomial product1 | 10 / 10 | 16 / 47 | 16 / 68 / 16 |

Exact sample controls reach 16/120/15 and 16/68/16 at budget10,
equal or better than the learned routes. At budget3 Q0 finite
saved ops improve 80%, Q0 polynomial 100%, Q1 finite 11.5% and
Q1 polynomial 77.8%. These are matched proof-call *ceilings*,
not matched actual work: the new route intentionally consumes
extra witness point evaluations and additional calls after first
proof; proof counts and witness evaluations are fully retained.
No claim of acceleration over exact symbolic arithmetic.
All six learned models certify 31 of 32 attainable pool minima
at budget10. Scope is minimum in each finite candidate grammar,
not globally minimal expression in unrestricted algebra.

## 7. Reproduction

From repository root, NumPy and existing R37 dependencies required:

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_proof_training.py --out /tmp/r39 --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_guarded_training.py --out /tmp/r39 --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_calibration.py --out /tmp/r39 --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_witness_search.py --out /tmp/r39/witness.json.gz
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_polynomial_discovery.py --out /tmp/r39/polynomial.json.gz
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39_monotone.py --out /tmp/r39/monotone.json.gz
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r39_training_receipts.py
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r39_proof_receipts.py

Run both `--panels 0` and `--panels 1` for the training recipes.
Four focused proof tests pass (witness pruning, polynomial proof and
modular alias rejection, hard grid cap, monotone incumbent/minimum).
Standalone proof replay independently rechecked all 672 monotone searches, 625 accepted incumbent improvements, 1,504 failed-proof witnesses, 1,366,976 exact witness-sieve point evaluations, and 355 minimum-cost certificates. Standalone training replay reproduces all 36 actual derivative
weights/calibration binaries and exact heldout word, bit, NLL metrics
(max NLL discrepancy 0). Frozen protocols, compact proof receipts,
training histories, and actual binary files under `benchmarks/r39_stem`.
No production routes, prior benchmarks, or competition submissions
changed.
