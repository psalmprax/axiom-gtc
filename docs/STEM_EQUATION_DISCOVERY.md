# Verified equation discovery with neural proposal and learned arithmetic

The recurrent STEM models previously solved known arithmetic templates.
This study asks a harder question: infer an unknown equation from numerical
observations, reject incompatible or underdetermined explanations, and
choose informative additional measurements. The study distinguishes
three methods. No physical quantum advantage or general autonomous
scientific discovery is established.

## Finite grammar and independent proof referee

All 108 syntax combinations of three distinct variables, six permutations,
two binary-tree arrangements, and +, −, × are canonicalized by exact
multilinear polynomial coefficients into **26 distinct functions**. The
training data consist of three observed inputs and outputs, with operands
0–4; no program is in the prompt. A four-character program code represents
permutation, tree arrangement and two operators. Three observations form
a fixed-width prompt, and the model emits the code or '?'. The exact
polynomial referee accepts a proposed equation only if it is the **unique**
consistent grammar member. Otherwise it abstains. Programs can be equivalent
syntactically but are canonicalized algebraically before training.

120/32/44 disjoint measurement panels yield 2,529 training, 661 validation
and 1,069 test prompts. Five equation classes are excluded from positive
training and validation: `0a*-`, `0a-+`, `0m-*`, `1m*-`, `3a*-`.
Test has 755 uniquely identified seen-class prompts, 185 uniquely identified
heldout-class prompts, 85 ambiguous prompts and 44 inconsistent perturbed
controls. Exact enumeration resolves all 940 unique cases and abstains on
all 129 ambiguous/inconsistent prompts.

## Experiment 1: stand-alone neural proposal

Existing sparse-anchor quantum-hybrid and parameter-matched classical
Transformer, 25 epochs, same examples and order, fresh training
(16,243 / 16,230 parameters), validation NLL checkpoint selection. Two
initialization seeds, same fixed test panel. Top-three rank is computed by
scoring **every** canonical candidate; it is not cheap beam search.

| Seed | Model | Seen greedy /755 | Unseen greedy /185 | Seen top3 /755 | Unseen top3 /185 | Ambiguous correct abstentions /85 | Inconsistent abstentions /44 |
|---|---|---:|---:|---:|---:|---:|---:|
| 261236 | hybrid | 187 | 1 | 434 | 3 | 4 | 1 |
| 261236 | classical | 189 | 0 | 451 | 0 | 8 | 2 |
| 261237 | hybrid | 190 | 1 | 462 | 3 | 10 | 3 |
| 261237 | classical | 219 | 0 | 474 | 0 | 5 | 1 |

The stand-alone proposal model is weak: hybrid greedy verification accepts
188/940 and 191/940 unique cases; classical accepts 189/940 and 219/940.
Both hybrid runs identify only one of 185 heldout-class prompts. Independent
verification prevents wrong guesses being endorsed, but it does not make
the neural model correct. Exact exhaustive enumeration remains substantially
stronger. Both hybrid runs are slower than classical training.

Encoded execution replay used four test prompts on the actual latest
64-data/12-logical simulator (mask 619317511169). Both X1/Z3 and X5/Z3
ideal-syndrome panels reproduced all greedy proposal strings across 4,560
recoveries each (9,120 total). All four raw guesses were incorrect, so this
shows stable execution, **not** increased scientific accuracy or physical
noisy-extraction validation.

## Experiment 2: learned-arithmetic candidate search

Instead of relying on the weak neural proposer, the existing learned carry
and product cells evaluate the candidate symbolic programs themselves.
The host enumerates the 26 canonical equations, dispatches learned signed
arithmetic and caches values by observed coordinate without using observed
outputs. The independent polynomial evaluator checks the resulting candidate.
There are 2,158 computed candidate values across 83 distinct coordinates,
zero mismatches against the exact reference, in each of two hybrid and two
classical model combinations. On the full 1,069 test prompts, each combination:

- selects and verifies all 940 uniquely determined equations, including all
  185 from the five equation classes excluded from the stand-alone model's
  training;
- abstains on all 85 ambiguous and 44 inconsistent cases;
- matches all 104 additional signed out-of-grid evaluations.

This is verified program search using actual learned arithmetic, not
unconstrained generative discovery. Exact conventional enumeration gets the
same result. Learned hybrid evaluation takes about 2.21–2.33 s, classical
about 1.05–1.14 s; the direct exact polynomial evaluator is simpler and no
quantum speed advantage is shown. Tests disable the training arithmetic and
symbolic oracles to confirm inference does not access them.

## Experiment 3: active experimental design and open coefficients

Starting with two observations in each of 1,144 grammar worlds (44 panels ×
26 functions), the minimax partition criterion requests an observation that
minimizes the largest remaining candidate group. It resolves all 1,144 with
467 additional queries, versus 729 for the first lexicographic separating
measurement. Worst additional query count 1 versus 4; 35.94% fewer extra
measurements. This is observation count, not compute speed; both are
classical exact selection policies.

A separate open-coefficient discovery expands the space beyond the 26
equations: the 20 monomial tensor features of total degree ≤3 in three
variables. Choose rank-increasing measurements, recover arbitrary rational
coefficients by Gaussian elimination, independently reproduce with SymPy
exact solve, then check 12 out-of-grid holdout coordinates.

- 40/40 randomly generated cubic-or-lower laws recovered exact coefficients.
- 800 acquisition measurements versus 817 for passive first full-rank
  order; fixed full-rank 20-point simplex design ties whenever available.
  Both approaches require separate validation observations.
- 20/20 quartic out-of-family controls rejected by out-of-grid holdout,
  despite aliasing on the acquisition grid.
- 12/12 rank-deficient constrained geometries abstained before querying.

This is bounded exact polynomial interpolation with rigorous controls;
it does not imply the open world is polynomial, a theorem about unseen
domains, or that a neural model independently discovered the law.

## Reproduce

Linux x86-64 CPU, Python 3.12, Torch 2.10.0+cpu, optional SymPy:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_equation_discovery.py \
  --out /tmp/eq.json --checkpoint-dir /tmp/eq-checkpoints
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_learned_equation_search.py --out /tmp/eq-search.json
PYTHONPATH=src python benchmarks/stem_open_polynomial_discovery.py \
  --out /tmp/poly.json
```

Receipts pin data, checkpoint hashes, per-category results and active query
counts. Existing STEM and QEC benchmarks, production defaults, and native
binaries are unchanged. Next: larger grammar families, unknown operator
or term structure, noisy observations, and independent real STEM benchmarks.
