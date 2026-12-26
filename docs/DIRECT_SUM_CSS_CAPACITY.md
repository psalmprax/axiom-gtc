# Expanded exact CSS capacity: 128 data / 24 logical

Research-only sidecar based on AXIOM-GTC `4e4c4b0`. The admitted T12
[[64,12]] certificate, source, native binaries and previous frozen benchmark
are unchanged. `DirectSumCSSCode((parity_twelve_css64(),)*2)` builds a
disjoint exact [[128,24]] code using shifted Python-integer masks, with X/Z
ranks 38/66 and 24 paired logical witnesses. The rate stays 24/128=12/64.
Each logical branch has 2^38 physical support words; no physical basis
array is allocated. Two independent copies cannot improve code distance,
so this is a capacity comparison, not a new low-error candidate.

## Independent ideal-noise composition

Pinned upstream certificate `benchmarks/data/qec64-parity-next1112.json`
contains the exact rational T12 interval at independent physical X error
probability 0.001 and Z 0.0001 with ideal measured syndrome. For identical
independent blocks, the probability of at least one failure is
`1-(1-p)^2 = 2p-p²`, monotone in p. The benchmark computes lower and upper
bounds with exact Fraction arithmetic before conversion.

| Geometry | Joint ideal failure lower | Joint ideal failure upper |
|---|---:|---:|
|T12 [[64,12]]|3.271640164072005e-11|3.285520965238441e-11|
|2×T12 [[128,24]]|6.543280328036972e-11|6.571041930368936e-11|

Each constituent's bound is unchanged; probability of any block failing
roughly doubles. This comparison is independent ideal data errors and
ideal syndrome only, not physical gates, syndrome extraction, hardware
or per-logical-qubit probability. 4,096 sampled IID two-block trials
(8,192 constituent block recovery requests) all admitted with no observed
logical failures; such a small panel cannot independently validate a
1e-11 rate. Exact composition, not the sample, provides the bound.

## Actual compact simulator

`DirectSumCSSSector` holds normalized complex logical factors and a signed
global X/Z Pauli frame. Each native 64-site decoder is reused on the
corresponding measured syndrome only; full representative syndromes are
verified for both blocks before any state mutation. Abstention preserves
the frame. Residual logical characters are applied to the appropriate
factor, not discarded. Physical amplitudes and logical amplitudes are
queryable without materialization.

A gate merges only its incident factors; any factor over 16 simultaneously
active sites is refused before mutation. No approximation or entanglement
truncation. Arbitrary 12-logical states in each disjoint block are supported,
but a cross-block gate between two full 12-site factors is explicitly refused.
No arbitrary entangled 24-logical state is claimed. The common original
native X7 and exact packed Z ML decoder context is reused across both
blocks: 105,640 and 2,097,208 bytes respectively. No new native binary is
required.

| Actual workload | Logical coefficient bytes | Validation |
|---|---:|---|
|24 active independent one-qubit factors|768|512 exact amplitude queries|
|Two arbitrary 12-logical factors|131,072|512 exact logical queries, physical max error 4.17e-25|
|16 active cross-block entangled factor|1,048,576|max dense-reference state error 2.78e-17|

Full arbitrary dense 24-logical complex128 coefficients would require
268,435,456 bytes (not allocated); two 12-site factors save a factor of
2,048 in coefficient storage because the cross-block state is separable.
All 24 single factors save more only because their state has the stronger
product structure. These are coefficient payloads, not RSS.

Two arbitrary 12-logical initial states, 23 gates per block plus 23 rounds
of conditioned X3/Z3 physical data faults on both blocks: 8.510ms median
expanded replay versus 4.687ms + 6.559ms for independent ordinary
MultiCSSSector replays. Output amplitude comparisons are exact. Three
local trials include logical state setup and result creation; common native
decoder construction/fault generation excluded. This is a local matched
structured result, not a general speed guarantee.

The 16-active factor ran 34 actual abstract gates with cross-block CNOT,
a nonzero second Schmidt coefficient 0.599 across the block cut, and a
full independent dense 16-bit bit-index gate oracle. Median gate time
8.206ms versus 25.744ms; the exact scope is the same 16-active logical
state, not unrestricted 128 physical amplitudes. After 16 actual dual-block
X3/Z3 recovery rounds, fidelity was 0.9999999999999991. An undetected
logical witness reduced fidelity to 0.02136, confirming that the simulator
does not silently erase logical faults. The gate timings exclude those
subsequent recovery rounds.

## Replay

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_direct_sum_css.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/direct_sum_css_benchmark.py --out /tmp/direct-sum-css-replay.json
```

Receipt `benchmarks/direct-sum-css-receipt.json` pins source/geometry,
exact probability fractions, T12 input certificate, actual native decoder
payload and three timings per workload. Runtime observations are not
certified, and no default is promoted. Tests validate exact ranks,
independent small dense complex physical-amplitude comparison, atomic
abstention/malformed representatives, actual native recovery, and
explicit factor-size refusal.
