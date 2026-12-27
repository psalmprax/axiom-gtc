# R6: exact low-frontier occupation contraction for multilayer photonics

This standalone continuation generalizes the R5 two-layer ring separator to multiple layers and arbitrary complete matchings of passive two-mode gates. It was derived without external paper lookup. It is an exact algebraic simulator of an ideal lossless model, not a physical quantum computer or evidence of new physical effects.

## Derivation

For each two-mode transfer block B, given input occupation (a,b) and output (x,y), the unnormalized polynomial coefficient is zero unless a+b=x+y. Otherwise the coefficient is the finite convolution

```
sum_{max(0,x-b)<=k<=min(a,x)}
  binom(a,k) binom(b,x-k)
  B00^k B10^(a-k) B01^(x-k) B11^(b-x+k).
```

This follows by two binomial expansions of the two incoming linear forms. It applies to exact real or Gaussian-integer entries. Each occupied wire has an integer occupation between adjacent layers. Input and requested output occupations are fixed. Every gate supplies one sparse factor for the four occupations of its input/output wires, with the coefficient above. Multiplying all gate factors and summing over **all** intermediate wire occupations gives the output coefficient C(q). This is signed/complex coherent addition, not a sum of independent probabilities. Intermediate normalization cancels in unnormalized polynomial substitution.

For each intermediate wire, sum photon inputs in its past causal cone; also sum requested output occupations in its future causal cone. Neither can be smaller than the wire's occupation along any individual photon-conserving path, so their minimum is a safe upper bound. These are exact occupation limits; no small amplitude is thresholded away.

Perform sparse factor joins on shared wire occupations, then sum out one occupation at a time. Choose the next variable deterministically by minimum estimated frontier domain cardinality, then frontier size, then wire identifier. Incremental incidence maps and a versioned priority heap update only affected neighbors after elimination. This is general sparse variable elimination rather than a fixed ring formula. Search order changes efficiency, not amplitudes. Local binomial kernels use a bounded cache; all Gaussian-integer components are Python integers.

Each layer is a complete disjoint matching of modes. All two-mode blocks in the same layer have exactly orthogonal columns with a common nonzero squared norm d_l. This restriction makes the common normalization global: for N input photons,

```
probability(q) = |C(q)|^2 * product_i q[i]! /
                  (product_i n[i]! * (product_l d_l)^N).
```

All integer/probability arithmetic is exact using Python arbitrary-precision integers and Fraction. Both real and imaginary parts are retained. For arbitrary mixed scale within a layer, idle modes, loss, distinguishable photons, nonlinear interactions or arbitrary nonunitary gates, this exact normalization/model does not apply; such input is not claimed supported.

The sparse joins and per-gate factors enforce row bounds and cumulative product/trial work bounds; exhaustion raises CapExceeded (no approximate success). These are not a guarantee of total process memory or universal runtime. Broad frontiers, high occupations and greater circuit depth may still be exponential.

## Verification

The separate full-state baseline applies each gate sequentially to a sparse global polynomial, using repeated linear-form multiplication rather than the binomial contraction kernel. It also checks exact reference probability mass. Small tests enumerate every output occupation for depths 1–5, including complex phase layers and non-ring crossed matchings; each coefficient is checked against full propagation. The independent permutation oracle supplied separately evaluates a composed single-photon transfer and labelled slot permutations, without using this factor elimination algorithm.

The fixed medium benchmark uses 16 queries generated via random nonzero local pathways before timing. Final output amplitudes may cancel. A further 32 randomly selected nonzero reference outputs are checked separately and excluded from measured time. This is not a sample from the physical output distribution. Setup and query cost is measured jointly: the explicit method is charged for its global dictionary build because the task is to compute from the circuit and inputs without an already-built state. A warm prebuilt dictionary can of course answer point queries faster.

The benchmark includes a new genuinely deeper connected ring (3–5 layers) with complex phase and real-integer cases. Tracked peak Python allocation is measured by tracemalloc in a separate run; this is not total RSS or external hardware memory. The larger cases only measure selected queries, not whole probability mass, sampling, global support count or a comparison to infeasible full-state propagation.

## Frozen observed metrics

| Modes / photons | Layers | Phase | Explicit reference rows | Setup + 16 query speed ratio | Python peak allocation ratio |
|---|---:|---|---:|---:|---:|
| 6 / 3 | 4 | Gaussian integer | 56 | 0.16× | 0.40× |
| 10 / 5 | 4 | Gaussian integer | 1,967 | 2.89× | 7.41× |
| 10 / 10 | 3 | real integer | 49,202 | 19.16× | 246.93× |
| 12 / 6 | 5 | real integer | 11,387 | 5.07× | 9.26× |
| 14 / 7 | 4 | real integer | 64,493 | 37.40× | 184.74× |

All matched query coefficients and additional nonzero reference checks agreed exactly; each explicit reference distribution summed to exact rational 1. The six-mode comparator is faster and uses less traced memory. The depth-five case has up to 1,125 factor rows and a 12-variable frontier versus 51 rows/9 variables at 14 modes/depth four. Greater depth is observably more expensive even at fewer modes.

| Larger connected circuits (Gaussian integer) | Queries / nonzero | Median panel time | Max factor rows | Max frontier variables |
|---|---:|---:|---:|---:|
| 64 modes, 32 photons, depth 4 | 8 / 7 | 148.53 ms | 29 | 9 |
| 64 modes, 32 photons, depth 5 | 8 / 3 | 589.38 ms | 452 | 14 |
| 96 modes, 48 photons, depth 4 | 8 / 6 | 244.35 ms | 28 | 9 |

No explicit baseline was run for these larger circuits, so no additional speed ratio is claimed. The larger coefficients include exact imaginary as well as real values, e.g. (0,9720) at 64 modes/depth four. These results concern selected output coefficients only and not a universal simulator of all photonic states.

## Reproduce

```bash
python -m unittest test_frontier -v
python benchmark.py > receipt.json
```

The simulator and benchmark are portable standard-library Python. Separate source hashes and observed metrics are in the frozen receipt.
