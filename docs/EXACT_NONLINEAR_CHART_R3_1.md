# Exact nonlinear coordinate discovery (VQC R3.1 / ecosystem R5)

This separate increment extends the dormant-axis invariant to CCZ and
CCX, preserving the R5 core. CCZ changes sign on the joint -1
eigenspace of three commuting Hermitian inverse-frame Z generators.
Before applying that existing exact operator, find available dormant
axes sequentially for each generator. Reserve each mapped X axis.
A later generator commutes with the earlier ones; after selecting a
different dormant control, its controlled Pauli conjugation therefore
leaves every reserved X axis invariant. The implementation explicitly
checks this, retains all unlocalized generators, and applies the
unchanged exact bounded CCZ expansion. CCX uses its prior exact H-CCZ-H
decomposition. The complete candidate, including the certificate and
factor changes, commits only if the nonlinear operation succeeds.

An already-active saturated system can still require exponential
storage. This does not claim that arbitrary CCZ circuits are easy,
nor that a physical CCZ was optimized; only its classical state
representation has changed. Localized cubic blocks can merge their
three fresh factors, rather than merging all previously active factors
touched by the original large-coordinate Pauli masks.

## Matched local challenge

Five new hidden-coordinate fixtures (seeds 322119+n) prepare H on every
wire, apply a seeded dense CNOT network, disjoint three-wire CCZs, and
a second dense CNOT network. The true intermediate state is a product
of cubic phase blocks. By uniform magnitude under both phase changes
and bit permutations, every output basis probability is exactly
2^-n. For phase-sensitive checks, independently conjugate a single
input X from each of two disjoint cubic blocks through the suffix
CNOT network. Each expectation is exactly 1/2, their product 1/4;
a nonidentity output Z expectation is zero. This defeats a test that
only checks flat output probabilities. Every old/new run receives
identical caps: maximum factor support 64 and aggregate support 4096,
8 exact probability probes and 4 Pauli probes, isolated process.

| n | R4 factored | R5 core | R5 nonlinear | Peak terms | R5 nonlinear total |
|---:|---|---|---|---:|---:|
| 6 | exact | exact | exact, slower than R4 (0.453x) | 16 | 0.0050s |
| 12 | cap | cap | exact | 32 | 0.0088s |
| 24 | cap | cap | exact | 64 | 0.0149s |
| 48 | cap | cap | exact | 128 | 0.0513s |
| 96 | cap | cap | exact | 256 | 0.2027s |

Peak process RSS at 96 wires was 18048 KiB including interpreter and
runtime overhead. The 96-wire CLI produced norm one, all exact
analytic probes, and 16 sampled labels. A cap refusal is not a
speed ratio. The small regression is deliberately recorded; only
choose this chart when its predicted savings justify certificate and
reframe overhead.

Separate independent blind nonlinear fixtures include mixed T/CCZ
cases as well as cubic blocks, through 96 wires. See the ecosystem
independent comparator and correctness receipts for actual results;
the local tests also compare 80 new mixed four-wire circuits against
the frozen exact monolithic engine, verify 1280 basis values and 640
Pauli expectations, and reject CCZ and CCX cap failures atomically.

## Reproduction

```sh
PYTHONPATH=src python -m unittest discover -s tests -p test_exact_nonlinear_chart.py -v
PYTHONPATH=src python scripts/benchmark_nonlinear_chart.py
PYTHONPATH=src python -m axiom_gtc.exact_multiaxis_cli examples/exact_frame/multiaxis-hidden-nonlinear-96.json
```

The optional JSON backend is nonlinear, including both dormant and
multiaxis charts. It emits nonlinear_certificates per actual CCZ/CCX
step, including sequential generator-localization witnesses and
before/after inverse-frame SHA256. Results are exact projective
probabilities and Hermitian observables. No global phase, physical
hardware, arbitrary quantum supremacy, or novelty claim.
