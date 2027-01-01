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
