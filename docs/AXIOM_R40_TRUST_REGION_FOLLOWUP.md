# R40 follow-up — conflict projection and dual-domain guard

Primary R40 is complete and verified independently. This follow-up
addresses residual destructive learning without promoting a new default.

## Partial full-model trust experiment (R40.1)

Preregistered full-model experiment calculates separate primitive
and direct counterexample proof gradients, projects away the proof
component opposing the primitive gradient, adds a primitive anchor,
and requires two independent validation folds to accept each block.
Under concurrent CPU demand, each matched full-model arm consumed
35–79 seconds. The experiment was deliberately interrupted after
three completed arms to avoid delaying primary publication. Q0
primitive accepted 12 updates and gained 0.065 percentage points
of word accuracy; Q1 primitive/proof both rejected all updates.
The three binaries/receipts are archived. Nine remaining
arms were not completed, no matched comparison or promotion is
claimed. See `benchmarks/r40_stem/trust_partial_status.md`.

## Completed constrained calibration trust region (R40.2)

Freeze the same six actual R39 starting model weights. Learn only
24 calibration parameters (six inverse-temperature log scales and
eighteen per-operator/per-bit biases) from exact direct proof gradients.
For proof gradient h and primitive gradient g, use

    h' = h + max(0, -<g,h>/||g||²) * g
    combined = h' + 0.25*g

so <g, combined> ≥ 0.25||g||², an explicit first-order non-conflict
certificate before the finite step. Incorrect training-word traces
carry weight1, correct ones 0.1. Both matched methods compute both
gradients on same sampled training proof assignments; primitive
control takes g, proof route takes combined. Normalize step, constrain
all parameters within ±0.5. Every attempted four-update block can
only be accepted if independent proofs establish that word hits
do not decline on either of two validation topology folds and
NLL does not increase; at least one fold must improve.
Rollback otherwise. Six blocks × four attempts per arm, same budgets.
Heldout seed40008 separate; no heldout selection.

| Seed/model | Start word accuracy | Primitive guarded | Proof projected/guarded | Proof accepted updates |
|---|---:|---:|---:|---:|
| 0 quantum | 81.64% | 81.58% | 81.64% | 4 |
| 0 trig | 68.88% | 68.95% | 69.08% | 4 |
| 0 product | 97.20% | 97.20% | 97.27% | 24 |
| 1 quantum | 51.11% | 51.11% | 51.11% | 0 |
| 1 trig | 49.54% | 49.54% | 49.54% | 0 |
| 1 product | 55.53% | 55.53% | 55.73% | 8 |

Proof-gradient calibration is non-destructive on this particular
fresh holdout: **six of six** arms retain or improve exact-word
accuracy and retain or improve word NLL versus frozen start.
Product seed0 NLL 0.152391→0.134792 and seed1 0.764183→0.762313.
Two proof arms reject all update blocks. Q seed0 remains level,
primitive control loses one word; proof seed0 trig improves three
words, but primitive NLL slightly stronger. Proof Q1 and trig1
tie start rather than improve. Proof gradients encountered 31
conflicts across 144 attempted proof updates; every projected
direction satisfies its recorded non-conflict dot certificate.
This small layer and rollback avoid observed destructive changes
on this panel; they do not prove OOD robustness for arbitrary
data. Product-state models remain competitive or stronger.
No quantum-specific superiority.

Actual 12 calibration binaries and complete receipts stored.
The partial R40.1 three full-weight binaries and all 12 completed
R40.2 calibrations independently replayed together: all 15 binary hashes, exact heldout
word/bit counts, NLL discrepancy 0.0. No earlier file modified; no new
production default promoted.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r40_calibration_trust.py --out /tmp/r40 --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r40_calibration_trust.py --out /tmp/r40 --panels 1
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_r40_trust_receipts.py
