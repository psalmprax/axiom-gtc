# Direction 7 — causal interaction-coherence interventions in AXIOM

Source: Kesiku and Garcia-Zapirain, [How Quantum Circuits Actually
Learn: A Causal Identification of Genuine Quantum Contributions,
arXiv:2603.16321v2](https://arxiv.org/html/2603.16321v2), originally
17 Mar 2026, revised 24 Dec 2026. The actual revised full text
compares 60 depth contrasts in four-qubit classifiers and attributes
a reported +7.0 percentage-point directional-readout effect to
coherent versus classically controlled interaction (95% interval
4.3–10.0 pp; 47/60 significant configurations). The landing-page
abstract still describes the earlier 43-configuration mediation
analysis. These are authors' classifier results, not our measured
word-accuracy effects; we transfer the intervention methodology
rather than reproduce their data or code.

## Exact physical intervention in existing model

The actual AXIOM R37/R40 17,355-parameter common-warm model has
a 23-channel eight-wire residual using eight commuting parameterized
ZZ rotations. Each ZZ is represented exactly as
CNOT(c,t)-RZ_t(a)-CNOT(c,t). Four gate-slot interventions:

- E: coherent CNOT.
- C: CNOT then complete Z dephasing of its control, physically
  equivalent to measuring control, applying the corresponding
  target flip, and forgetting the classical measurement result.
- P: replace CNOT with identity, retaining local rotations.
- D: dephase control without flipping target (a matched
  decoherence-only diagnostic).

All four keep the shared base/trunk, identical residual input angle
mapping, affine chart and readout slots. Thus the intervention
measures the effect of this residual, not the entire hybrid model.
C-NOT dephasing in this *commuting diagonal* design can suppress
all non-Z channels on addressed controls; classical bits return
to their starting values after CNOT-RZ-CNOT. E-C therefore measures
interaction coherence including associated quantum correlations
and decoherence, not pure entanglement, and not hardware speed.

A separate interleaved direct CNOT–RY residual tests a noncommuting
architecture with the same 8 wires, 16 angles and 23 readouts.
Within each design, parameters, gate slots, training inputs,
initial weights and update budgets are held fixed; physical
gate counts and compute time need not be equal.

Exact Pauli-polynomial compilation propagates CNOT Clifford masks,
partial-channel adjoints and local trigonometric factors. Coherent
ZZ compiled polynomial equals the historical residual polynomial
exactly. Independent dense 256×256 density matrix channel
simulation agrees on selected output observables (<1e-12); analytic
VJP agrees with directional finite differences (<2e-8).
Coherent entanglement versus classically controlled separability
(PPT) and all-Z diagonal null controls pass. No earlier file or
default model route changed.

## Fixed trained R40 checkpoint interventions

Actual quantum checkpoints from the prior R40 primitive-guarded
training, two seeds; exact reconstruction of old coherent logits
checked. Fresh deeper STEM expression DAG holdouts, 48 expression
clusters ×32 assignments =1,536 words, 4,608 bits per panel.
All four modes use **the identical already-trained weights**.

| Panel | E coherent | C controlled/dephased | P no interaction | D dephase only | E-C word accuracy 95% CI |
|---|---:|---:|---:|---:|---:|
| 0 | 86.78% | 58.72% | 61.33% | 58.72% | +28.06 pp [24.80,31.18] |
| 1 | 52.73% | 47.66% | 48.89% | 47.66% | +5.08 pp [2.28,8.01] |

This shows dependence of a coherent-trained residual on coherence
at inference. It is not a fair comparison of learning capacity:
C/D erase 22/23 residual readouts in panel0 and 18/23 in panel1.
C and D have identical features and outputs in this admitted design.

## Matched learning, 600-step pilot

Each design/arm starts from identical actual archived R6 warm
weights and zero residual output weights, hence initial logits
match exactly. Original R37 quantum-selected edges and readouts
are fixed for all controls; no heldout selection. Same 600 full-model
AdamW updates, batch32, 19,200 target presentations per arm;
validation-only selection every 100 steps. Two archived panels,
independent deterministic train mini-batches and heldout expression
sets, identical within each paired comparison. Exact known
grammar learner is 100% on all heldout labels, not used in model
inference. Equal training budget, not equal realized FLOP count;
actual timing separately recorded.

| Panel/design | E coherent | C controlled/dephased | P no interaction | D dephase only | E-C word accuracy 95% CI |
|---|---:|---:|---:|---:|---:|
| 0 ZZ | 27.34% | 32.75% | 18.68% | 32.75% | −5.40 pp [−8.66,−2.28] |
| 0 CNOT-RY | 31.12% | 33.14% | 17.38% | 32.94% | −2.02 pp [−3.71,−0.39] |
| 1 ZZ | 30.21% | 18.82% | 30.53% | 18.82% | +11.39 pp [7.88,14.39] |
| 1 CNOT-RY | 29.10% | 19.08% | 29.17% | 18.23% | +10.03 pp [7.36,12.50] |

The 95% intervals are paired 4,000-resample **expression-cluster**
bootstraps, stratified across six families. They are conditional
on each trained pair and do not estimate uncertainty from only
two architecture/training panels. No independent label
pseudoreplication. Both seed0 coherent arms lose to dephased
controls in exact word accuracy and NLL; both seed1 E beat C but
are slightly weaker than P by word accuracy. This contradicts
universal coherence advantage. Pilot word accuracy is lower than
prior 1,200-step R37 training, so a separate longer-horizon
confirmation is preregistered; no pilot result overwritten.

Actual 16 pilot checkpoints, 14 unique binary payloads; the two
ZZ C/D pairs are byte-identical and receipts reference shared
NPZ blobs with original aliases. Full per-expression metrics,
bootstrap effects, data/weight/sample hashes and timing retained.

## Fixed-weight coherence dose and information diagnostics

Posthoc descriptive test on the same fixed-weight holdouts:
retained coherence per CNOT eta, after both CNOTs per ZZ edge.
Exact scalar factor eta^(2*k) on each coherent Pauli expectation,
where k counts controls in its X mask. Independent density channel
checks intermediate doses and eta=0 agrees with C.

| Retained coherence eta | Panel0 word accuracy | Panel1 word accuracy |
|---|---:|---:|
| 1.00 | 86.78% | 52.73% |
| 0.90 | 84.44% | 52.02% |
| 0.75 | 78.26% | 50.59% |
| 0.50 | 65.30% | 48.70% |
| 0.25 | 60.29% | 47.85% |
| 0.00 | 58.72% | 47.66% |

On 16 fixed actual primitive answer-token latent inputs per model,
coherent mean half-register entropy was 0.375/0.422 bits and
mean log-negativity 0.683/0.682. C/D have no negativity within
numerical precision and positive mixed-state reduced entropy;
P pure product negativity zero within numerical precision.
The descriptive correlation of E half-register entropy with
E-C correct-bit probability delta was −0.098/+0.012, not a
causal mediation estimate. This illustrates why entropy alone
is not a reliable proxy for the operative coherence effect.

## Reproduction and limits

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_causal_stem.py --out /tmp/causal --panels 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_causal_stem.py --out /tmp/causal --panels 1
    python scripts/deduplicate_direction7_checkpoints.py /tmp/causal
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_direction7_causal_receipts.py /tmp/causal
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_dose.py --out /tmp/dose.json

No physical experiment, arbitrary quantum advantage, general
language-model improvement, or reproduction of the paper's
specific benchmark claimed. The strongest existing product
controls on different prior frozen panels remain competitive or
better, including R40's 100% bounded heldout word accuracy.

## Strong non-neural and archived-model alternatives

The exact non-neural known-grammar control is explicitly implemented,
not just inferred from the verifier: reconstruct a table of 384
primitive input/operator word outputs from the 1,152 training bit
labels and compose this learned table on the heldout expression DAG.
It recovers **6,144/6,144** words across all four new causal holdouts,
independently checked by integer and bit-ripple evaluators. It is not
used for model inference or training selection.

Separate descriptive frozen architecture check: actual R40
primitive-guarded quantum, trig, and product models evaluated on
exact same causal holdouts. These models differ in selected
dictionary/training history, so not a pure CNOT intervention.

| Panel / holdout | Archived Q | Archived trig | Archived product |
|---|---:|---:|---:|
| 0 pilot | 86.78% | 68.75% | **99.93%** |
| 0 longer | 84.31% | 66.73% | **99.93%** |
| 1 pilot | **52.73%** | 49.41% | 43.49% |
| 1 longer | 50.85% | **52.15%** | 41.08% |

Product panel0 predicts 1,535 of 1,536 exact words on both new
holdouts, NLL 0.0939/0.0974, stronger than quantum 0.3536/0.3677.
Panel1 trig gives lower NLL than quantum in both sets despite
variable exact-word rankings. This strengthens the conclusion
that positive causal E-C contrasts in individual architectures do
not establish overall quantum model superiority.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_symbolic_control.py --out /tmp/symbolic.json
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_archived_controls.py --out /tmp/archive.json

## Preregistered 1,200-step confirmation

All 16 additional arms completed from the identical warm starts,
same matched training protocol but 1,200 steps (38,400 target
presentations per arm) and initial LR0.0015 corresponding to prior
R37. Fresh independent 48-DAG holdouts seed41027/41028. Validation
only checkpoint selection, no heldout adaptation. The previous
600-step pilot remains unchanged.

| Panel/design | E coherent | C controlled/dephased | P no interaction | D dephase only | E-C word accuracy 95% CI |
|---|---:|---:|---:|---:|---:|
| 0 ZZ | 84.83% | 59.38% | 72.20% | 59.38% | +25.46 pp [22.40,28.58] |
| 0 CNOT-RY | 64.71% | 56.05% | 74.22% | 62.76% | +8.66 pp [5.40,11.98] |
| 1 ZZ | 36.00% | 56.84% | 54.88% | 56.84% | −20.83 pp [−24.55,−16.93] |
| 1 CNOT-RY | 68.62% | 69.14% | 59.51% | 67.38% | −0.52 pp [−3.84,2.80] |

The longer training improves absolute performance on this distinct
panel, but changes the sign of the E-C effect relative to the pilot.
Panel0 ZZ has a real positive residual-coherence learning contrast
under the matched intervention (E-C NLL −0.5372); panel1 ZZ has
a clear negative contrast (E-C NLL +0.1633). In panel0 direct
CNOT-RY, E beats C but loses to the no-interaction P control
(74.22%). Panel1 direct CNOT-RY E-C word difference is
indistinguishable from zero in this conditional interval, although
E has better NLL by 0.1891. C-D effects differ by architecture:
direct CNOT-RY panel0 controlled interaction loses 6.71pp to
dephase-only, whereas panel1 gains 1.76pp with interval spanning
zero. These are architecture-dependent effects, not a universal
benefit of quantum mediation. The strongest frozen product-state
model remains 99.93% on panel0.

Independent receipt replay reproduced 32 trained and 8 fixed-weight arms, exact heldout word/bit counts and NLL discrepancy0; paired bootstrap receipts exact. Across both training horizons 32 actual trained arms / 28 unique
binary payloads (duplicate old ZZ C/D pairs preserved via receipt
alias). No generic LLM or hardware quantum advantage established.
Future work should use several additional independent training
initializations/data splits and larger real STEM tasks, and
pre-register alternative architectures before choosing winners.

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_causal_stem.py --out /tmp/causal-long --panels 0 --steps 1200 --lr .0015 --seedoffset 20 --skip-fixed
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_direction7_causal_stem.py --out /tmp/causal-long --panels 1 --steps 1200 --lr .0015 --seedoffset 20 --skip-fixed
    python scripts/deduplicate_direction7_checkpoints.py /tmp/causal-long
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/verify_direction7_causal_receipts.py /tmp/causal-long
