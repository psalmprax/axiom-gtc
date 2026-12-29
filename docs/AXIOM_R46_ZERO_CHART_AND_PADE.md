# R46 zero-chart extraction and exact Padé degree control

**Opt-in research only.** R39+ remains the complete research benchmark.
No default changes, official KMB export, competition input or physical-hardware
claim. The generic R46 extraction has a real zero-pivot gap. This experiment
both lowers a coherent recovery for that extraction and exposes an independent
synthesis failure hidden by previous panels.

## Related research across publication years

- Khattar et al., [Verifiable Quantum Advantage via Optimized DQI Circuits](https://arxiv.org/abs/2510.10967)
  (2025, revised Nov 2026), develops low-space reversible extended Euclidean
  algorithms for the actual DQI bottleneck. This motivates degree-adaptive
  rational reconstruction, not a claim that the following code reproduces
  their circuits.
- Yu and Loeliger, [Reverse Berlekamp-Massey Decoding](https://arxiv.org/abs/1301.7236)
  (2013 v2), extends the decoding/inverse construction to general polynomial
  moduli. Its algebra motivates our independently derived Euclidean
  reconstruction modulo the actual node product U. The paper does not
  provide this implementation's coherent gate cost.
- Salazar Celis, [Numerical Continued Fraction Interpolation](https://arxiv.org/abs/2109.10529)
  (2021, revised 2023), explores Thiele node selection and early termination.
  Its numerical setting does not establish a correct finite-field quantum
  branching scheme.
- Derevyagin and Meynig, [A remark on Chebyshev rational functions,
  multipoint Padé approximants and Noise](https://arxiv.org/abs/2606.13965)
  (June 2026, revised July), studies multipoint Padé/Thiele recurrences
  and numerical noise. Degree constraints motivate an independent
  rational reconstruction control, not a claimed reproduction.
- The previous R45 projective construction and R46 bilinear projection
  are unchanged. This work preserves their explicit arithmetic gate IR.

## 1. Interior zero pivots are not just a low-weight tail

On 294 earlier cases, zeros appeared as alternating tail flags starting at
the number of errors. That observation does **not** justify a weight-only
chart flag. For a fixed collection of w distinct nonzero error locations,
the first k extension-node chart values are linear in their magnitudes.
Choose w=2k+1 and solve the 2k homogeneous GF4096 constraints obtained by
expanding k zero extension values into their two coordinates. A full
row-rank system has a one-dimensional nullspace; retain only a vector
with all nonzero magnitudes. This constructs legal planted examples, not
tampered syndromes or a change to the verifier. Their initial k node
values are exactly zero.

Fixed actual panel seed 464671: 72 random rows (every weight 0–35
twice), and 18 forced rows (k=1,2,3,4,5,8,12,16,17 twice each). The
historical R45/R46 word-level swap-tail synthesis recovered **84/90**;
all six k=12,16,17 cases with w=25,33,35 returned wrong errors.
A separate unit test constructs another k=17,w=35 exact counterexample
with seed 464689. Early zero flags are observed even in w=3 fixtures.
All of these inputs are legally correctable Reed-Solomon syndromes.
No complete-decoder error rate or score is inferred from this deliberately
oversampled adversarial panel.

## 2. Coherent explicit-chart extraction

At each stage the recurrence preserves a nonzero projective pair
(n,d). Carry starts nonzero, and the updates are invertible since the
node differences are nonzero. Compute the coherent flag f=[n=0].
Controlled-SWAP the 24-bit pair, then perform the existing measured
divide d/n. Since n after swap is nonzero, the existing rank-84 phase
repayment remains valid. Retain the flag until reverse extraction.
Reverse first multiplies d by n, reverses controlled-SWAP, then clears
the flag by recomputing the original predicate. No Z-basis syndrome
measurement, host dispatch, or assumed pivot schedule.

A second version computes the 24-bit zero predicate using a conjunction
chain, retains its final flag, X-measures/resets 22 internal conjunctions
and repays each outcome exactly with PCZ on its two unchanged controls.
On reverse, rebuild the antecedents, X-measure/reset the known final
predicate and all antecedents, and settle every debt. The elementary
identity is phase (-1)^(r·ab) from measuring an AND bit ab in X with outcome
r, canceled by the identical conditional CZ. This holds for every
possible r; new selector correctness does not depend on sampling HMR
outcomes. On 4-bit (n,d), all 255 nonzero pairs and all 32 measurement
transcripts were replayed forward/backward (8,160 signed comparisons).
All were exact. The complete full-size prior measured arithmetic is
replayed with independent forward/reverse random HMR outcomes, not
an exhaustive enumeration of all its thousands of measurement bits.

### Actual full-size research gate stream executed

Same 90 cases, exact heads, carry, flags and scratch checked at midpoint;
syndrome and all ancillas restored with independently seeded reverse HMR.
All cases have zero signed phase/restoration errors in extraction.

| Extract + restore | Generic R46 | Explicit flags/unitary selector | Measured selector |
|---|---:|---:|---:|
| Width |889|924|924|
| CCX |187,362|192,192|**190,617**|
| HMR |16,560|16,560|18,135|
| CX |10,971,080|10,974,440|10,974,440|

Generic R46 resource census is a historical comparison only; its generic
promise excludes these zero charts, so it is not correctness-equivalent.
Measured selector trades 1,575 CCX for 1,575 HMR plus PCZ debt operations
relative to the exact unitary-selector route; fixed explicit metadata
is still 35 wires too wide. The stored flags cannot simply be inferred
from zero heads: the local normalization forces one component nonzero,
so a generic (n,d) pair has q²−1 possibilities but only q(q−1) ordinary
normalized output possibilities, q=2^24. An extra distinction is needed
for *this* local primitive, not necessarily every global representation.

## 3. Compact head-flag alphabet (information bound, not a gate schedule)

Because a switched chart always has head=0, each head/flag symbol has
q+1 possibilities (q ordinary head values and one switched-zero symbol).
Injective rank/unrank of a 35-symbol vector in radix q+1 takes
ceil(log2((2^24+1)^35)) = **841 bits**, one more than the 840 raw
head bits instead of 35 explicit flags. Python pack/unpack checked
all 90 actual transcripts, the 17^3 small alphabet over three words
exhaustively (4,913 distinct states), and rejected illegal flag/head
aliases. This is a credible narrow representation hypothesis: the
earlier 888-address basic measured arithmetic plus one packed metadata
bit would fit the 889 target **if** efficient reversible random access,
incremental rank/unrank, and all workspace reuse were lowered. They
are not yet lowered. No achieved width or general lower bound is claimed.

## 4. Correct exact mathematical synthesis on the adversarial domain

For node product U=product q_i, write f=P/D for the proper rational
error transform. Let G=polynomial part of Uf. At every extension
node, G equals the value of the remainder of U P modulo D divided
by D (sign is plus in characteristic two). Thus find a proper rational
N/D matching all extension node values. Solve 2m linear equations
over the base field with deg(N)<m and monic deg(D)=m, then reduce
gcd(N,D) and normalize D. For legal syndromes with true degree t<=m,
a solution exists by multiplying the true pair by a monic polynomial
of degree m−t. Cross-product difference with the true pair has degree
at most 2m−1 and vanishes on 2m distinct conjugate nodes, so it is
identically zero. Reduced pair is unique, including zero/one.
Check the reduced interpolation equations explicitly (reject poles)
and require all locator roots to split and be simple over GF4096.
At each nonzero root x, recover e=N(x)/(x U(x)D'(x)).

The constrained CRT solve recovers all 90 planted error dictionaries,
including the six prior failures. It does not repair the historical
head synthesis in-place; it derives the correct pair independently.
For a computationally better word-level diagnostic, construct G
directly from original syndrome via constant convolution and perform
extended Euclid on U,G, stopping when remainder degree<m. Track
cofactor D, reduce gcd and normalize, and verify exact congruence
N=G D mod U. Same degree constraint, no dense 70×70 matrix.

Fresh seed464675 panel, same weight and forced-node design: both host
methods produce identical normalized N,D in all 90, and CRT independently
recovers every planted amplitude. Matched raw syndrome→normalized pair
timing (three alternating repeats per case, root scan excluded both):
Euclid median 30.56× and aggregate 27.12× faster than CRT. This is a
small CPU word arithmetic comparison, no coherent gate-count or hardware
advantage claim. Reversible lowering of this genuinely degree-adaptive
synthesis, compact chart encoding and integration with root normalization
remain open. R43's general Laurent route has a wide-domain coherent
alternative but far higher costs. No full-size competitive decoder yet.

## Reproduce

From GTC root with NumPy installed:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python -m unittest discover -s tests -p test_r46_zerochart.py -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r46_zerochart.py /tmp/zero-measured.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r46_zerochart.py /tmp/zero-unitary.json --unitary-selector
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r46_pade.py /tmp/pade.json
```

Receipts under benchmarks/r46-zerochart. All changes are additive.
Four focused regression tests passed including all local measurement
branches and exact early-zero adversarial control.
