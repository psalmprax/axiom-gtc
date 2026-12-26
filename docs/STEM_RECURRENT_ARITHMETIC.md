# Recurrent learned arithmetic, beyond the fixed-context STEM pilot

The place-aligned language model remained weak at larger unseen operands.
This separate research branch uses the same sparse-anchor causal Transformer
(16,243 hybrid / 16,230 classical parameters) as a learned digit transition
function. A deterministic host composes the trained model recurrently across
positions. This is a hybrid neural-program architecture, not a pure
end-to-end language model, quantum arithmetic acceleration, or physical QPU.

## Mechanism

The two finite transition types are addition (digit, carry) and subtraction
(digit, borrow), each taking two decimal digits and an incoming bit. The
training set enumerates all 2 x 10 x 10 x 2 = 400 local cases. Targets are
generated using standard integer arithmetic. The model predicts the digit,
then the next carry/borrow bit, then EOS causally. During inference the
host only parses nonnegative canonical decimal operands, aligns positions,
routes the predicted bit, handles the subtraction sign using operand
comparison, and assembles predicted digits. It does not evaluate the local
arithmetic oracle, cache its results, or inject correct intermediate bits.
Invalid model outputs explicitly abstain.

The first stop criterion is exact recovery of all 400 finite training cells
(checked every ten epochs), capped at 300 epochs. This is deliberately
learning all local transitions, not holding out some digit transitions.
A successful exhaustive local result plus recurrent composition is a
constructive explanation for generalizing to new operand lengths. It is not
a formal proof about every floating-point execution, platform or input
distribution. Inputs are explicitly bounded to canonical decimal strings
of 1–1,024 digits and batches of at most 1,024 pairs; tested long sizes are below.

## Results

| Seed | Mode | Epochs | Steps | Active optimizer s | Local cells /400 | Composed cases /680 |
|---|---|---:|---:|---:|---:|---:|
| 261229 | hybrid | 200 | 1400 | 17.12 | 400 | 680 |
| 261229 | classical | 280 | 1960 | 15.29 | 400 | 680 |
| 261230 | hybrid | 160 | 1120 | 12.50 | 400 | 680 |
| 261230 | classical | 190 | 1330 | 8.52 | 400 | 680 |

There are 64 random operand pairs plus four stress pairs per length
(3, 6, 12, 24 and 60 decimal digits), each evaluated for addition and signed
subtraction, for 680 operation cases per model. The same deterministic
problem panel is used for each model and seed; stress pairs include repeated
zero. Both hybrid seeds and both classical seeds solve every case exactly,
with no abstentions. This tests newly composed problems, not independently
held-out local cells. The hybrid needs fewer optimizer updates in both
seeds but more active wall time; therefore no quantum speed or general
learning advantage. A conventional arithmetic algorithm remains an exact,
cheaper strong baseline for these known operations.

Checkpoint replays additionally compare singleton versus batched outputs
for every local cell, check 80-digit carry and borrow chains, and monkeypatch
the truth and table generators to fail if called by recurrent inference.

These are results for exact addition and subtraction only. The previous
structured Transformer still has limited standalone extrapolation and
low multiplication, XOR and modulo quality. A next research task is learned
digit multiplication/carry, division and exact rational operations followed
by multi-step STEM expressions and externally verified reasoning.
No existing benchmark, model defaults or QEC binary was overwritten.

## Reproduce

From repository root, Linux x86-64 CPU, Python 3.12 and Torch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_recurrent_arithmetic.py \
  --out /tmp/recurrent.json --checkpoint-dir /tmp/recurrent-checkpoints
```

All four trained checkpoints and full per-ten-epoch and per-length metrics
are committed with content hashes.
