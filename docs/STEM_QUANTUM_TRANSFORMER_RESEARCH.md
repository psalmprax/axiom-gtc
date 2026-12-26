# STEM quantum-hybrid Transformer: 10-epoch pilot

Research only, not a physical quantum computer or production STEM LLM.
This trains the existing two-block causal sparse-anchor hybrid architecture
(8 simulated logical circuit inputs, native RY/CNOT forward and adjoint) from
fresh initialization. The 64-data/12-logical QEC simulator is not used during
optimization; it is an optional execution/validation layer, not a claim of
fault-tolerant training. New STEM character vocabulary, not continuation of
the earlier Alice checkpoint. No production defaults were changed.

## Protocol

* Seven synthetic, exact integer-task families: addition, subtraction,
  force multiplication, modulo, XOR, rectangular perimeter, missing addend.
  Prefix `p:` identifies perimeter and `f:` identifies force; these are
  symbolic prompts, not natural-language questions or independent physics data.
* 1,253 training, 259 validation, 280 held-out operand-pair, 448 out-of-range
  (both operands 17–24) examples. Pair groups are disjoint across all families,
  including reversed operands, and no prompt repeats between splits.
* Two initialization/shuffle seeds: 261226 and 261227; dataset split fixed
  before training. Identical batches, AdamW, 32 examples/batch, answer-token
  cross entropy; validation-only best checkpoint; three-epoch early stop.
  Both matched arms completed all ten epochs (400 optimizer steps).
* The classical control uses the prior matched sparse-anchor baseline:
  16,230 parameters versus 16,243 hybrid. Equal-time classical receives
  extra optimizer steps until the hybrid's actual active optimizer wall time.
  Validation and startup excluded from timing. Greedy exact answer requires
  all characters plus the termination token, with no tool/solver assistance.
  No test-derived checkpoint selection.

## Results

| Seed | Model | Steps | Best epoch | Optimizer s | Test exact /280 | Test answer NLL | OOD exact /448 |
|---|---|---:|---:|---:|---:|---:|---:|
| 261226 | hybrid | 400 | 10 | 6.240 | 28 | 1.25599 | 3 |
| 261226 | classical matched | 400 | 10 | 3.903 | 18 | 1.28196 | 13 |
| 261226 | classical equal time | 617 | 11 | 6.247 | 21 | 1.31001 | 14 |
| 261227 | hybrid | 400 | 8 | 6.653 | 21 | 1.26482 | 17 |
| 261227 | classical matched | 400 | 8 | 3.774 | 14 | 1.28308 | 14 |
| 261227 | classical equal time | 766 | 13 | 6.655 | 18 | 1.29636 | 16 |

Across seeds, hybrid exact answer count 49/560 (8.75%) versus 32/560
(5.71%) at equal steps and 39/560 (6.96%) at equal optimizer time.
These are repeated evaluations of the same held-out pairs, not 560 independent
problems. OOD: hybrid 20/896 versus 27/896 and 30/896 classical.
Hybrid training is 1.60x and 1.76x slower than the matched classical control
at equal steps. No broad STEM or quantum advantage: all models are weak,
especially under operand extrapolation, and a deterministic arithmetic
solver can solve these constructed tasks exactly. Physics is only simple
integer force arithmetic. The next research gate is a distinct larger
held-out task suite, sufficiently trained classical baselines, true
natural-language and multi-step questions, and independent verification.
A 30–50 epoch follow-up should be treated as a fresh exploratory experiment,
not tuned repeatedly on these test pairs.

## Reproduce

From repository root, Linux x86-64 CPU with optional PyTorch and NumPy:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_quantum_transformer.py \
  --out /tmp/stem-receipt.json --checkpoint-dir /tmp/stem-checkpoints
```

Pinned observed environment: Python 3.12, PyTorch 2.10.0+cpu, single Torch
thread, deterministic algorithms. Committed receipt retains full per-epoch
validation curves, per-family exact counts, committed checkpoint SHA256s,
and data digest. The existing native feature binary is reused unchanged.
The checkpoint replay tests verify exact count, per-family answers and NLL.
