# Exact affine batch readout and sampling (VQC R2 / ecosystem R4)

The previous R3 checkpoint and all exact gate-compilation and simulation
benchmarks stay frozen. This opt-in implementation changes only the
computational readout, not the underlying gate algebra. It is not a
physical quantum computer, a new QEC code, a scalable universal
simulation claim, or a proof of novelty. Existing fast stabilizer,
tensor-network and exact stabilizer-frame methods are prior art.

## Algebra and complexity

Let the frame state be \( U\sum_b a_b |b\rangle/2^e \), where coefficients
are integers in the ring \(\mathbb{Z}[\omega]\), \(\omega^4=-1\).
Physical measurement rows \(P_j=U^\dagger Z_jU\) commute. Gaussian
elimination of their X masks tracks the exact Pauli phase and the
original physical row-combination mask. If the X rank is r, the n-r
diagonal rows determine a syndrome for each sparse frame word b and each
output index y. These constraints uniquely label a coset of the
translation span; incompatible sparse cosets contribute zero.

Reducing each active word b to its canonical coset representative under
the translation rows yields a known quarter-turn phase and a Walsh
character \((-1)^{m_b\cdot y}\). The exact probability is

\[
p(y)=2^{-2e-r}\left|\sum_{b\in\text{matching coset}}
i^{k_b}a_b(-1)^{m_b\cdot y}\right|^2.
\]

The chart stores one character and coefficient per active word, rather
than simulating a sequence of measurement projectors for every index.
The gate-step cache is invalidated on a successful mutation. There is
no claim of absolute complex amplitude/global phase. The arithmetic
remains exact integer cyclotomic; no numerical threshold.

The factored variant partitions inverse-Z rows against disjoint
frame-coordinate factors and builds charts on admitted local Cartesian
products. It never forms their global product. It checks aggregate and
maximum local term count and a conservative coefficient-length bound
before local expansion. On refusal, the previous exact component and
sequential projection backend is used; its own resource caps still
apply. This may be slower than the previous component approach.

The affine sampler further quotients the Walsh characters by the
diagonal-mask span. For each syndrome, character differences relative
to one anchor span d independent relative mask directions. A local
integer Walsh transform of dimension 2^d gives exact weights for all
relative-output labels. Parseval checks the sum equals the original
coefficient mass of that syndrome, and all sector masses sum exactly to
one. Given syndrome and relative label, solve the remaining independent
binary affine constraints and choose all free coordinates uniformly by
packed pseudorandom bits. The local table and total constraint-row caps are
preflighted; an inadmissible chart uses the old exact sampler, not
an approximation. A high-rank hard circuit may still exhaust classical
resources. Finite sampled frequencies are not an exact proof of the
entire distribution; tests additionally reconstruct exact weights on
each affine fiber.

## Local matched benchmark

`scripts/benchmark_exact_batch.py` compares the frozen R3 monolithic
frame with the sparse chart on seven archived oracle-selected nonzero
long-range circuits, 12/16/20 wires, 3/6/9 T gates, 16 probabilities each.
Three in-process repetitions; median times; identical complete exact
coefficient arrays. Query-only improvement 37–202x; full gate-build plus
query improvement 6.8–88.7x. These are local baseline comparisons, not
claims of universal external superiority. The implementation uses
unchanged gate state; readout storage is O(active support) in addition
to the existing tableau and state. No peak gate-support reduction is
claimed. The separately tested external comparison includes pure
Clifford regressions; use incumbent/stabilizer route for those workloads.

`scripts/benchmark_affine_readout.py` compares matched exact readouts
with the same inputs. Single in-process timing run, not a population
estimate:

- Phase GHZ, 64 wires, 128 draws: sequential 0.430s, affine 0.00201s,
  214x for sample-only.
- Phase GHZ, 128 wires, 128 draws: sequential 1.166s, affine 0.00738s,
  158x sample-only. Both widths have two relative table entries and
  all samples lie in the two allowed labels. Exact basis probabilities
  1/2 for each allowed label; all others zero by the affine constraints.
- Phase Bell, 64/128 wires, 256 exact probability queries including
  parity violations: the factored batch variant is a timing tie with
  the previous component backend (0.996x/1.004x). Exact coefficients
  all agree. Stored chart terms 64 and 128 vs global Cartesian terms
  2^32 and 2^64. This is a safe alternative, not a speed breakthrough
  for already-efficient disjoint measurements.

The exact chart methods work for arbitrary circuits in the admitted
gate set under fixed representation budgets, including CCX and CCZ.
No guarantee that the chart, sampler, or factorization is always more
efficient than an incumbent. The readout can still be exponential in
active support or independent relative-character rank. Post-merge factor
splitting, full circuit-state representation selection, and broader
external high-magic benchmarking remain open.

## Reproduction

From the repository root:

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_exact_batch_readout.py -v
PYTHONPATH=src python -m unittest discover -s tests -p test_exact_affine_sampling.py -v
PYTHONPATH=src python scripts/benchmark_exact_batch.py
PYTHONPATH=src python scripts/benchmark_affine_readout.py
PYTHONPATH=src python -m axiom_gtc.exact_readout_cli examples/exact_frame/affine-sampling-ghz-128.json
PYTHONPATH=src python -m axiom_gtc.exact_readout_cli examples/exact_frame/factored-batch-magic-128.json
PYTHONPATH=src python -m axiom_gtc.exact_readout_cli examples/exact_frame/factored-batch-bell-128.json
```

All examples and complete local result receipts are stored under
`docs/evidence/virtual-frame-r2/`. Query fields match earlier projective
CLI. Backends: `batch`, `factored-batch`, `affine-sample`. The two
monolithic routes admit the existing explicit support, step and
coefficient-bit limits; factor route adds chart term and aggregate
factor limits; affine sampler adds entry and row limits. No external
dependency required for simulation.
