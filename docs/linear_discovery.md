# Certified hidden-state reduction and random-access execution

2026-12-24. Follow-up to [recursive mathematical discovery](recursive_discovery.md).
The [original evidence ZIP](../benchmarks/results/AXIOM-Recursive-Discovery-Evidence.zip)
is retained unchanged. This experiment extends the earlier finite sparse-series
proof to a universal scalar recurrence certificate over a declared prime
field. It is not a GPU kernel, pretrained model, or proof about arbitrary
nonlinear systems.

## Separation of responsibilities

- SCIENTIA-X receives only scalar samples and uses the established
  Berlekamp-Massey algorithm to infer a monic connection polynomial,
  including transient/zero-tail cases. It requires at least twice the
  degree plus four observations. It has no access to the matrix, rank
  label or hidden state.
- MAG-GRAV independently verifies initial values and the Krylov residual
  against the original finite linear system. For system dimension d,
  field F, scalar sequence a_n = u^T A^n v, and monic candidate
  p(x) of degree k, the verifier checks u^T A^j p(A)v = 0 for j=0..d-1.
  By Cayley-Hamilton every later residual vanishes. This establishes
  the recurrence at all nonnegative indices over F, not a proof over
  the integers or reals. The certificate binds the system and recurrence
  by SHA256; it does not attest physical measurements.
- AXIOM-GTC implements exact logarithmic-index execution by polynomial
  powering, Bostan-Mori, and a compact companion-state power cache.
  Direct dense matrix powering and cached original-state powering
  are strong deterministic controls. All integer matrix products and
  convolution sums have bounded int64 accumulation at the declared
  maximum dimension (128) and prime (1000003).
- AXIOM-LOOP fits a fixed ridge log-relative latency model using six
  disjoint calibration cases. Six distinct evaluation systems, including
  a triangular matrix family absent from training, are excluded from
  fitting. The model can use only dimension, certified recurrence order,
  and index features. It must beat all fixed choices and a transparent
  heuristic by >=3% on every held-out system to promote. It does not;
  keep deterministic selection.

## Controlled experiment

Initial four-route pilot found that cache-aware dense powering was stronger
than naive repeated powering for many-query use. The follow-up introduced
a compact companion cache and fixed new calibration/holdout shapes and
seeds before measuring. 12 synthetic systems, 36 query indices (18
held-out), three measured invocations per arm and index, fixed random
starting order with rotated subsequent trials. The results are local
CPU observations, not a complete counterbalanced hardware study.
Every one of the five routes agrees exactly on every query. Independent
proof and full receipt replay pass. Original matrices remain available
to the verifier. All cache results count retained int64 array payload
only, not process RSS or peak memory.

### Held-out queries around index 2^40

| Fixture dimension -> order | Dense cached median us | Compact cached median us | Dense/compact retained payload |
|---|---:|---:|---:|
| 28 -> 4 | 18.29 | 14.89 | 48.20x |
| 52 -> 7 | 36.06 | 22.84 | 54.66x |
| 120 -> 9 | 106.99 | 23.81 | 176.42x |
| 52 -> 52 | 24.29 | 31.60 | ~1x |
| 100 -> 100 | 64.01 | 65.41 | ~1x |
| 84 -> 84 | 45.27 | 56.79 | ~1x |

The 120-dimensional case at index 1,099,511,628,079 returned
354787 by all five routes and was mathematically certified. Dense
power cache payload 4,725,120 bytes versus compact payload 26,784
bytes, 176.42x reduction factor. Warm query 4.49x faster than
dense cached powering; direct uncached dense powering 53.005 ms,
which is not the appropriate repeated-query comparator.

The compact route's setup (matrix preparation, scalar observations,
discovery, proof, and compact cache construction) was 104.992 ms versus
65.717 ms for the dense cache. At the distant query's measured 83.186 us
saving, a repeated identical profile would require at least 473 queries
to recover the additional setup cost. That is a local extrapolation,
not a measured 473-query endurance run. For the actual three-query
workload, cached dense powering has the best combined setup+query
time in all six held-out systems. Memory-constrained deployment may
still prefer the compact representation. No universal acceleration
claim is made. Full-order cases do not reduce state; deterministic
fallback is essential.

The learned policy in this study effectively chose compact for all
held-out queries: it tied the fixed compact route, with aggregate
runtime ratio 1.602 versus fixed dense cached route and 1.116 versus
the simple heuristic, excluding setup. The policy does not clear
the >=3% across-all-systems gate. Its setup-aware superiority is not
established; the benchmark supplies setup data independently.

### Adversarial case

A 20-state shift register returns zero for the first 12 observations.
The discovery grammar fits the zero sequence, but the independent
Krylov checker rejects it at residual index 19. The true value there
is 1. This prevents a plausible empirical extrapolation from becoming
an incorrectly certified mathematical identity.

## Reproduction and references

From sibling repositories at the pinned revisions below:
```bash
export PYTHONPATH="$PWD/non-neural-program-search/src:$PWD/mag-grav:$PWD/axiom-loop:$PWD/axiom-gtc/src"
OPENBLAS_NUM_THREADS=3 python axiom-gtc/benchmarks/bench_linear_discovery.py axiom-gtc/benchmarks/results/linear_discovery.json --replay
# To make a fresh observation, omit --replay and use a NEW output path.
```

See [raw results](../benchmarks/results/linear_discovery.json).
The benchmark reconstructs fixtures, verifies outputs, proofs, byte counts,
setup arithmetic and selection; recorded times are observations, not
attested clocks. The methods build on established mathematics:
[Berlekamp-Massey](https://sporadic.stanford.edu/reference/matrices/sage/matrix/berlekamp_massey.html)
and [Bostan-Mori, SOSA 2021](https://epubs.siam.org/doi/abs/10.1137/1.9781611976496.14).
The application here is a proof-gated synthesis, cache-reduction and
routing experiment, not a claim of inventing these algorithms.

## Remaining research gates

Extend beyond scalar finite-field linear systems; represent setup/precompute
cost and memory constraints in prospective selection; independently
benchmark on separately identified processor types. Real checkpoint
quality, GPU performance and general nonlinear matrix/tensor
transformation remain open. No GPU execution is claimed.

## Companion revisions and validation

- `psalmprax/non-neural-program-search`: `190d71ceb0ebe88180d9dce5de8d917eebc63832`
- `psalmprax/axiom-loop`: `863d9b6b2af31026e701e0e2dff3f8780aa3ef3f`
- `psalmprax/mag-grav`: `67d3a75a21b94aff4fb405425e1c944d12101cf3`

Validation: 63 GTC tests (60 passed, 3 GPU-dependent skips), 30 targeted cross-repository tests passed, changed modules compiled. Replay passed. Remote CI is not asserted.

