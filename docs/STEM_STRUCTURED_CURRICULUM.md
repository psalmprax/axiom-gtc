# Place-aligned STEM curriculum: larger training and matched controls

Research-only study of the existing sparse-anchor hybrid Transformer, using
an exact eight-qubit simulated RY/CNOT feature circuit and native adjoint.
No QPU, physical fault tolerance, or general language-model superiority claim.

## Changes

The pilot keeps the architecture, parameter counts, and old benchmark
unchanged. It trains from fresh initialization with 5,509 examples, 30 epochs
(2,610 optimizer steps), and a fixed validation holdout. The representation
aligns decimal place values and generates least-significant-first output:

* Raw addition prompt `m:17+29=`, answer `46!`.
* Aligned addition prompt `a:7912=`, answer `+6400!`.
  Digits interleave the ones of 17 and 29 then their tens; the answer encodes
  positive 0046 in reversed digit order. Operator prefix identifies the task.
* Missing-addend prompts encode the known first operand and the given sum,
  not the missing operand. All formats preserve the same mathematical task.

This is reversible input formatting, not a calculator or answer-bearing
feature. Exact answer decoding requires the emitted sign, digits and EOS.
Each arm uses the same group split and shuffled problem indices. Both
architectures receive both representations (same 16,243/16,230 parameters,
batch 64, AdamW 0.0025, context 16, fixed 30 epochs), and a fifth classical
aligned arm runs to the hybrid's active optimizer-wall budget. Validation
answer-token NLL alone chooses a checkpoint; NLL values across encodings
are not comparable because the targets have different lengths and padding.
All training runs are CPU-only. Timing is indicative, excluding setup and
evaluation. One model initialization seed (261228), not a claim of replication.

## Immutable split

| Panel | Problems |
|---|---:|
| Train (operands 1–32) | 5,509 |
| Validation | 483 |
| Prior held-out test pairs (1–16) | 280 |
| Prior OOD pairs (17–24; now pair holdout, **not** range OOD) | 448 |
| Fresh held-out pairs (one or both operands >24, ≤32) | 448 |
| Fresh range OOD (both 33–48) | 847 |

Unordered operand groups are disjoint across all panels, including all task
families and reversed operand order. The old pilot's validation and test
pairs were excluded from training; fresh validation/test groups were drawn
before training. The old test is a historical comparison only, not a fresh
benchmark. Synthetic arithmetic exercises are not real STEM prose, proof
tasks, external competitions, or independent physics data. A deterministic
arithmetic solver can solve all constructed problems exactly.

## Results

| Arm | Updates | Optimizer s | Old test /280 | Old OOD pairs /448 | Fresh test /448 | New OOD /847 |
|---|---:|---:|---:|---:|---:|---:|
| hybrid_aligned | 2610 | 57.44 | 175 | 156 | 232 | 8 |
| classical_aligned | 2610 | 28.53 | 174 | 206 | 240 | 28 |
| hybrid_raw | 2610 | 47.89 | 47 | 33 | 62 | 17 |
| classical_raw | 2610 | 25.83 | 45 | 44 | 69 | 16 |
| classical_aligned_equal_time | 5878 | 57.44 | 201 | 226 | 287 | 34 |

The aligned hybrid improves from 47/280 raw to 175/280 aligned on the old
test and from 62/448 to 232/448 on the fresh pair panel at equal step count.
Relative to the previous 10-epoch pilot (8.75% across two seeds), this is
a substantial improvement (62.5%) but changes training size and duration
as well as tokenization. At equal steps the aligned classical achieves
240/448 vs hybrid 232/448; at equal active wall time it achieves 287/448.
The larger-number extrapolation is weak for every arm (hybrid 8/847);
do not infer general STEM or quantum advantage.

The frozen hybrid branch ablation on fresh pairs: aligned full 232/448,
zero-input quantum circuit 63/448, zero readout 180/448; raw full 62/448,
zero-input 43/448, zero readout 61/448. The trained model depends on the
learned circuit, but this destructive intervention is not a retrained
classical baseline and does not establish a quantum advantage.

## Latest QEC execution test

The selected twelve-site 64-data/12-logical code (mask 619317511169)
replayed the actual trained aligned hybrid checkpoint on eight fresh
test contexts. Eight logical circuit sites were active; each context
uses four sparse circuit anchors. Fixed-weight X1/Z3 and X5/Z3 data
injections after each of 38 abstract gates triggered 1,216 ideal-syndrome
recoveries per panel, 2,432 total. All 48 answer-token argmaxes and logits
matched the native ideal model exactly on each panel. This validates
bounded execution, not noisy physical extraction or training on a QPU.

## Reproduction

From repository root, pinned Linux x86-64, Python 3.12 and Torch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_structured_curriculum.py \
  --out /tmp/structured.json --checkpoint-dir /tmp/structured-checkpoints
```

See the committed receipts and checksummed model checkpoints for exact
per-family results, splits and validation traces. The old benchmark files
and native decoder binaries are unchanged. Next steps: recurrent learned
digit-state transition, independent symbolic verification, then multi-step
natural-language STEM tasks on larger genuinely held-out benchmarks.
