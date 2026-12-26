# Learned multiplication and composed rational STEM arithmetic

The recurrent addition/subtraction pilot learned all 400 finite carry/borrow
transitions. This study adds a separately trained digit-product network of
the same sparse-anchor Transformer architecture (16,243 quantum-hybrid
parameters, 16,230 classical parameters). Each extended system therefore
uses two trained small models: 32,486 hybrid or 32,460 classical parameters.
No physical quantum hardware or general-purpose language-model superiority
is implied.

## Method and scope

* Train all 100 ordered single-digit product cells (0–9 × 0–9). The model
  emits units, tens and EOS; exact training-cell coverage is measured every
  ten epochs, with a 500-epoch cap. Product cells are not held out.
* Multiply unseen multi-digit integers using learned digit products and
  previously learned carry/add transitions, then compose grade-school rows.
  The host aligns strings; neither a multiplication table nor the true
  integer product is supplied to inference.
* Divide using long division with repeated learned subtraction. The
  surrounding deterministic host uses string-magnitude comparisons and
  counts up to nine subtractions per quotient position; invalid output,
  non-decreasing remainder, or divisor zero explicitly abstains.
* Reduce unsigned fractions through Euclidean gcd computed using that
  division, then use learned multiplication and addition for fraction
  products/sums. Zero denominator abstains.
* Evaluate two fixed expression skeletons: quotient/remainder or reduced
  rational of (a*b+c)/(d+e). Solve the known linear template ax+b=c using
  learned signed difference and rational normalization; a=0 cases abstain
  rather than claiming a unique answer. A host selects the operator/template.
  This is not natural-language reasoning or autonomous equation derivation.

Only the test/training oracles use Python integer multiplication, division,
modulo and Fraction. Inference is learned cell composition with deterministic
algorithmic control, not a pure end-to-end LLM. Domain: canonical unsigned
decimal operands (signed differences and signed linear solutions supported),
bounded 256-digit strings and multiplication operand-length sum ≤256,
test widths 3–24 digits. The known standard arithmetic algorithm remains
a cheaper exact reference. No advantage over deterministic arithmetic is
expected or measured.

## Training and composed results

| Seed | Model | Product cells /100 | Epochs | Steps | Active optimizer seconds | Composed cases /204 |
|---|---|---:|---:|---:|---:|---:|
| 261231 | Hybrid | 100 | 60 | 240 | 2.145 | 204 |
| 261231 | Classical | 100 | 50 | 200 | 1.086 | 204 |
| 261232 | Hybrid | 100 | 90 | 360 | 2.913 | 204 |
| 261232 | Classical | 100 | 60 | 240 | 1.409 | 204 |

Both architectures and both seeds solve the same deterministic test panel:

| Task | Exact per model |
|---|---:|
| Multiplication, 3/6/12/24 digits (including products of two 24-digit inputs) | 64/64 |
| Division, 3/6/12/24 digit dividends | 64/64 |
| Reduced fraction addition/products | 36/36 |
| Integer/rational multi-step expressions | 40/40 |
| Signed rational linear equations (separate carry-only evaluation) | 52/52 |

The total is 256/256 per architecture/seed, with zero abstentions on valid
tasks. Each seed reuses the same generated panel; counts across seeds
are not independent. Zero-divisor and singular-equation controls abstain.
The hybrid takes more updates and more active wall time on the product
primitive, so the exact result does **not** show quantum training advantage.
The strong outcome is reliable compositional extrapolation within the
known arithmetic programs, not a discovery of new arithmetic or proofs.

## QEC-integrated execution

The actual trained hybrid carry and product feature circuits were both
replaced by the existing encoded inference bridge on the selected 64-data /
12-logical code, mask 619317511169 (8 logical circuit sites used).
The complete five-answer panel produced 391, 9801, quotient/remainder
(23,0), (111,0) and reduced 5/6 in both X1/Z3 and X5/Z3 fixed-weight data-fault
conditions. Each panel carried out 18,924 ideal-syndrome recoveries
(37,848 total), with identical final answers to the unencoded trained models.
No physical check extraction, noisy ancillas, hardware, logical gadget
compilation or threshold is established.

## Reproduce

From repository root, Linux x86-64 CPU, Python 3.12 and Torch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_recurrent_extended.py \
  --out /tmp/extended.json --checkpoint-dir /tmp/product-checkpoints
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_recurrent_linear.py --out /tmp/linear.json
```

All prior benchmark files and native libraries remain unchanged. The new
four product checkpoints are checksummed in the receipt, as are the exact
reused carry checkpoints. Separate receipts preserve linear and QEC results.
Tests verify all cells across singleton/batch execution, replay hashes,
forbid training oracle/table use during composition, and exercise bad
domains, corrupted product predictions, zero divisors and singular equations.
Future research should introduce genuine task selection, unseen expression
structures, symbolic equation discovery, and independently reviewed STEM
benchmarks; compare a strong deterministic solver and a matched classical
language/agent architecture rather than claiming superiority from finite
arithmetic tables.
