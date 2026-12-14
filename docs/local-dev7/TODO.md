# Research and implementation gates

Status: [x] implemented in initial reference candidate; [ ] outstanding. A gate closes only with recorded evidence; this is not a percentage-weighted checklist.

## G0 — Reference foundation
- [x] Exact integer/rational matrix multiplication and optimal chain planning, with scalar work budget.
- [x] Rational valuations and p-adic norms, coprime CRT with canonical reconstruction.
- [x] Planar shared-index convex-hull cost, with degenerate geometries and input validation.
- [x] Local test suite and deterministic controls; CI configuration.
- [x] Initialize private GitHub repository and master/stage/feature branch structure.
- [ ] Import full source, configure branch protection, confirm exact-head CI on Python 3.10–3.13; independent review.
- [ ] Select distribution license and record provenance of mathematical claims.

## Reference hardening (G0/G1 overlap)
- [x] Logical input/output/work/coefficient caps and entry-constrained matrix-chain plans.
- [x] Dense exact typed tensors and explicit multi-axis contraction.
- [x] Certified planar cost intervals and bounded CRT integer recovery.
- [x] Finite-field rank and bounded Smith diagonal invariant oracle.
- [x] Pin CI actions to full commits.
- [x] Bounded precision-propagating p-adic field balls including negative valuations (ABI v6).
- [ ] Byte-level live-memory accounting, stronger security isolation and correlated uncertainty / broader numerical precision semantics.
- [x] Bounded general coordinate sparse exact contraction, including scalar and multi-axis joins, native and reference.
- [x] Bounded full integer SNF transforms and certificate tests (32×32, coefficient/work rejection).
- [x] Fixed absolute-precision integral p-adic ring operations and unit division.
- [ ] Scalable SNF algorithms, automatic dense/sparse selection, compressed-layout optimisation, precision-propagating Q_p arithmetic and theorem-level specification.

## Native foundation repair (before G1 promotion)
- [x] Compile C++17/GMP native dense contraction and matrix multiplication; standalone C ABI and explicit Python binding.
- [x] Differential native vs reference tests, negative controls, standalone sanitizer smoke test; local verification script.
- [x] Native port of remaining existing reference mathematical kernels and chain planner (ABI v2 historical).
- [x] Native whole-chain execution and optimal logical peak-entry planning, including evaluation order and caps (ABI v3).
- [x] Joint work-under-live-entry-cap Pareto planner (ABI v4), default live API; independent exhaustive validation.
- [x] Bounded rational reconstruction with explicit uniqueness/coprimality checks in Python and C++ (ABI v4).
- [x] Optional Linux subprocess containment across all current native operation families, timeout and transfer rejection tests, actual CPU/AS limit harness.
- [x] Initial concurrent native smoke tests (256 tasks across eight threads).
- [ ] Rust core and versioned ABI consumer; differential testing against native and reference code.
- [ ] Stress actual native kernel exhaustion, audit parent/worker allocations, add security isolation where necessary, byte-level live-memory accounting, native search-exhaustion stress and general DAG optimisation, zero-copy or batched interface, fuzzing, broader concurrency, portability, native package build and performance benchmarks.

## G1 — Mathematical fidelity
- [ ] Review original ETG/ATG and adelic manuscripts; map definitions, hypotheses, propositions and status to implementation spec. No implicit unproved assumptions.
- [ ] General typed tensor IR and tensor-network planning, advanced sparse layouts and comprehensive resource bounds; integrate the implemented dense/sparse contraction primitives.
- [ ] ETG: higher-dimensional mean-width estimates with error bounds; shared-index instances and negative controls; explicitly separate conjectures from theorems.
- [ ] ATG: finite fields, modular matrices, integrate the implemented bounded Smith normal form and rational reconstruction, valuation-aware tensor examples, integrate bounded precision-propagating p-adic field semantics and extend where justified.
- [ ] Adelic comparisons only for proven or explicitly conditional tensor families; certificates and independent review.
- Gate: small independently calculated fixtures, property tests, rejection of out-of-domain inputs, exact certificates where possible.

## G2 — Representation and optimisation
- [ ] Tensor-network graph and contraction planning with memory and arithmetic costs; deterministic fallback.
- [ ] Representation equivalence and cost-aware arithmetic-domain selection (conversion and reconstruction included).
- [ ] Hardware-calibrated data movement and geometry cost models; do not identify theoretical geometry with measured energy or latency.
- [ ] Compare conventional planning with ETG, ATG, combined and negative-control features on frozen workloads.
- Gate: correctness parity, compilation overhead and resource measurements against strong baselines; no promotion without incremental benefit.

## G3 — Compiler/runtime
- [ ] Rust-native core and differential tests; toolchain lock and reproducible builds (foundation work starts before G1).
- [ ] Typed MLIR dialect, verifier, passes and lowering to existing CPU/GPU backends.
- [ ] Certified numerical error and exact semantics contracts; compositional Lean/SMT checks where applicable.
- [ ] Runtime resource budgets, profiling, deterministic plan provenance, safe fallback and versioned API.
- Gate: differential tests, invalid IR rejection, benchmark reproducibility, independent review.

## G4 — ISA/assembler
- [ ] Profile real workloads and select stable bottleneck primitives before ISA design.
- [ ] Specify RISC-V custom encodings, ABI, memory semantics, exceptions, and reference interpreter.
- [ ] Assembler/disassembler, simulator and compiler lowering; differential execution and fuzzing.
- Gate: instruction-level correctness and incremental performance evidence versus existing ISA/vector extensions.

## G5 — Hardware
- [ ] RTL for measured bottleneck kernels; reference simulator equivalence and synthesis.
- [ ] FPGA prototype, timing closure, resource utilisation, latency, throughput and power measurements including transfer costs.
- [ ] ASIC feasibility only if FPGA/compiler results justify cost; no manufacturing commitment.

## G6 — Integration and research evaluation
- [ ] Audit overlap with SCIENTIA-X and APEDP before porting reusable functionality.
- [ ] Optional versioned Python/Rust/C ABI adapters; no circular dependencies; downstream fallback and integration tests.
- [ ] Quantum simulation benchmarks with low/high entanglement controls, error and rank growth.
- [ ] Neural/tensor compiler, scientific and exact arithmetic workloads with independent frozen tests, matched resource budgets and reproducible comparisons.
- [ ] Independent external review; publish only appropriately qualified results.

The consolidated GitHub TODO.md also includes deferred performance research P01–P12; preserve it on import.
