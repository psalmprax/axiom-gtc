# NEXUS-QEC R6–R14: bounded research components and validation

This note records the stage checkpoint `48bdba63f2eef0767a376922ddfc889f42065448`
(January 1, 2027). It separates independently reproducible source behavior from
larger NEXUS-QOS claims. The existing stable reference ABI and frozen benchmark
registry have not been replaced by these experiments.

| Component | Implemented scope | Not established |
|---|---|---|
| `research/nexus-qec/` | Four C++17/GMP kernels and CMake build; bounded order-three one/two-observable masses, terminal continuation norm, and path transfer | General decoder optimality, complete large-distance proof from this directory alone, hardware validation |
| `hardware_css_geometry`, `hardware_joint_search`, `hardware_code_core` | Exact small CSS code checks, basis screening, tensor-product stabilizer factor witnesses | Universal geometry search or full-scale physical architecture; exhaustive distance certificate is capped at width 15 |
| `hardware_mass_bound` | Integer-rounded lower success mass and explicit upper failure bound for the supplied independent categorical channel and decision | An unconditional hardware or extreme-tail physical error guarantee |
| `hardware_posterior`, `qwp_signed_posterior` | Bounded float64 Walsh reconstruction, one-observable signed posterior, explicit incremental factor leases and projections | Exact rational posterior or rigorous 10^-23 error inference from float64; R14 syndrome width ≤24, local signature rank ≤4 |
| `qwp_quantum_processor` | Typed gates, adjacent inverse cancellation, exact sparse factored-frame dispatch up to 256 qubits under support/step budgets; MPS dispatch up to 64 with bounded bond/steps and possible truncation | Universal 10M-qubit state-vector simulation, native hardware, blanket quantum speedup; MPS is approximate when truncation occurs |

## Explicit acceptance gate

The main `verify-local.sh` runs unittest discovery. Standalone pytest functions
are not thereby collected, and the historical CI did not build the separate
R6 research CMake project. The explicit `qec-research-r6-r14` job instead runs:

```sh
python -m pip install numpy==2.2.6 pytest==8.4.2
# CMake, C++17 compiler and GMP development headers are also required.
bash scripts/check_qec_research.sh
```

This selects all five previously added R10–R14 test modules, plus independent
small-domain R14 dense and rational-convolution oracles, and builds the four
R6 native kernels in a clean temporary Release directory. CTest checks tiny
categorical posterior masses and finite-tree transfer/terminal norms, including
output-budget and domain refusal. It does not imply a full noisy-path or large
circuit proof. Source is tracked; binaries are rebuilt rather than checked in.

## Admission policy

No experimental wide-posterior candidate or historical incumbent is changed
here. Any new implementation must pass explicit input-domain checks, matched
current-head runtime/memory/accuracy holdouts across both axes and noise
regimes, and an independent replay. Faster kernel timings alone are not a
system-wide improvement or stronger physical error-rate certificate.

## Optional transfer certificate

OpenAI's arithmetic tensor curve research (December 30, 2026; pinned public
release commit `a2bbc6fd79ca59f967fa6599169d1e688ca75185`) motivated
a finite representation-aware audit. IV, Theorem 18.6 pp.148–149 uses cyclic
trace identities; VII.B p.1 shows that equal rank can hide different weighted
kernel/cokernel data. Here an exact marked weighted partition verifies
(MP=PQ), not equality of traces or ranks. This is independent engineering;
it does not implement or verify the general arithmetic tensor curve.

The new optional audit is not wired into execution dispatch. Exact integer
replay compares every arc state over the terminal rounds and 16 uniform norm
rounds, and compares final norms to the unchanged compiled native
`terminal_norm` executable. The CTest gate includes a new regular weighted
graph, irregular graph, parallel/zero-weight edges, mutation controls,
malformed interfaces, resource limits and a forged certificate decision.

Two existing sealed optimized R5 distance-13 X/Z graph fixtures, replayed with
the same R6 terminal convention and 128+16 rounds:

| Quantity | X | Z |
|---|---:|---:|
| Directed arc states | 12,170 | 12,170 |
| Exact quotient classes | 11,976 | 11,976 |
| Independent state comparisons | 1,752,480 | 1,752,480 |
| Native weighted multiplications | 1,752,480 | 1,752,480 |
| Quotient weighted multiplications | 16,680,384 | 16,680,384 |
| Conservative cost proxy | 19,684,988 | 19,684,988 |
| Admission | Retain native | Retain native |

The state compression is only 1.59% and quotient multiplication count is
9.52 times the optimized native algorithm. The local experimental replay
(including independent baseline and quotient) took roughly 4.54–4.73 seconds
per basis, plus roughly 0.58–0.60 seconds setup; unchanged native took about
0.46 seconds in this test environment. These are one-run observations,
not a performance guarantee. Raw sealed graph fixtures are not committed;
their source-file hashes are, respectively,
`e66ce06e6ce9428275c6899169ad139cbf322fcd0f0bdb1a51c5473a8d7f055e` and
`0749cdfac614bb2ba2db61ce00da684425a6c71fc04270a4c440e90f1c88040e`.
Native output norms and every reconstructed state matched exactly. **No
performance improvement or new logical-error bound is claimed.** The
forward complete block-transfer recurrence with pair/triangle/quadrangle
corrections is outside this audit's scope; physical hardware and other
benchmark incumbents are unaffected.

### Bounded exact logical-mass certificate

`axiom_gtc.exact_logical_mass.exact_logical_mass` computes the
one-observable MAP failure directly as
`sum_s min(P(s,0), P(s,1))` using exact rational categorical XOR
convolution, avoiding the float64 subtraction `(1 - sum(abs(d))) / 2`
that can round a nonzero 1e-23 probability to zero. The same independent
path is available via `IncrementalWalsh.exact_decision()` for a committed
fault multiset (including after a patch). The original numerical decision
method and published benchmarks are unchanged. Float inputs mean exact
binary probabilities; provide Fraction inputs to specify exact decimals.
The verifier returns sparse decisions and an exact Fraction probability;
there is no truncation, discarded mass, or rounding. It refuses above its
explicit support, update, location or denominator budgets instead of
claiming a bound. It supports a single observable and up to 24 detector
bits, including projections, and certifies independent categorical XOR
models only. It does not certify correlated locations, physical hardware,
large distance circuit-level models or the NEXUS-QOS hardware target.
