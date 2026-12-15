# AXIOM-GTC — Master TODO and research gates

Status: 2026-12-15. Reconciled from the local dev6 TODO and the deferred performance roadmap. [x] means implemented in the documented dev7–dev12 scope now imported to GitHub; local validation does not imply remote CI success. [ ] means open. The local dev7 bounded p-adic ball implementation has passed local verification and is not promoted. This checklist is not a percentage-weighted completion metric. Close gates only with evidence. Preserve one active implementation branch targeting stage; master is stable.

## G0 — Reference foundation
- [x] Exact integer/rational matrix multiplication and optimal chain planning, with scalar work budget.
- [x] Rational valuations and p-adic norms, coprime CRT with canonical reconstruction.
- [x] Planar shared-index convex-hull cost, degenerate geometries and input validation.
- [x] Local test suite and deterministic controls; CI configuration.
- [x] Initialize private GitHub repository and master/stage/feature branch structure.
- [x] Import complete local source, tests, historical progress and validation logs; reconcile with GitHub documentation without overwriting it (source commit `e892e1c`, all 43 Git blob hashes matched).
- [ ] Configure branch protection and verify exact-head CI on Python 3.10–3.13.
- [ ] Select distribution license and record provenance of mathematical claims.
- [ ] Independent review (external dependency tracked separately).

## G0/G1 — Reference hardening
- [x] Bounded adaptive dense/sparse plan, independent Smith certificate verification, exact-source p-adic refinement and coarse native higher-dimensional mean-width bounds (dev12).
- [x] Bounded integer dot direct/modular selection with inferred CRT bound; scalar rational product formula check, not general adelic tensor comparison.
- [ ] Tight normalized geometric price bounds and proposition-level ETG/ATG/adelic verification; full-default native exhaustion witness and Rust execution validation.
- [x] Logical input/output/work/coefficient caps and entry-constrained matrix-chain plans.
- [x] Dense exact typed tensors and explicit multi-axis contraction.
- [x] Certified planar cost intervals and bounded CRT integer recovery.
- [x] Finite-field rank and bounded Smith diagonal invariant oracle.
- [x] Pin local CI actions to full commits.
- [x] Bounded general coordinate sparse exact contraction, scalar and multi-axis joins, native and reference.
- [x] Bounded full integer SNF transforms and certificate tests (32×32, coefficient/work rejection).
- [x] Fixed absolute-precision integral p-adic ring operations and unit division.
- [ ] Byte-level live-memory accounting and stronger security isolation.
- [x] Bounded precision-propagating Q_p ball arithmetic including negative valuations (local dev7, ABI v6).
- [ ] Correlated uncertainty, automatic refinement and broader numerical precision semantics.
- [ ] Scalable SNF algorithms, coefficient-growth mitigation, automatic dense/sparse selection, compressed-layout optimisation.
- [ ] Theorem-level mathematical specification.

## Native foundation repair (before G1 promotion)
- [x] Native aligned signed-int64 borrowed-buffer batched dot path with exact GMP accumulation, byte/work checks and rejection tests (dev12 ABI 10).
- [x] Native library/header CMake install verification; worker minimal environment and timeout process-group kill (bounded scope).
- [x] Initial Rust checked kernel and versioned ABI consumer source + pinned CI configuration (Rust execution validation still open).
- [x] Pilot exact-integer latency and peak RSS measurement, reproducible script and raw samples; broader competitive benchmarking remains open.
- [x] Configurable native joint planner candidate and state ceilings; actual reduced-threshold C++ exhaustion, recovery, concurrency and worker propagation tests (dev11 ABI v9).
- [x] Native per-operation scalar and bulk coefficient input byte accounting, direct ABI rejection and thread-local restoration (dev10 ABI v8).
- [x] Aggregate bulk coefficient input byte budget before Python-to-native transfer (dev9); shared across operands and worker integration.
- [x] Per-thread native serialized output budget with per-engine configuration, distinct exhaustion status, restoration and isolated-worker integration (dev8 ABI v7).
- [x] Compile C++17/GMP native dense contraction and matrix multiplication; standalone C ABI and explicit Python binding.
- [x] Differential native vs reference tests, negative controls, standalone sanitizer smoke test; local verification script.
- [x] Native port of remaining dev2 reference mathematical kernels and chain planner (ABI v2 historical).
- [x] Native whole-chain execution and optimal logical peak-entry planning, including evaluation order and caps (ABI v3).
- [x] Joint work-under-live-entry-cap Pareto planner (ABI v4), default live API; independent exhaustive validation.
- [x] Bounded rational reconstruction with explicit uniqueness/coprimality checks in Python and C++ (ABI v4).
- [x] Native Smith certificates, integral p-adic ring and coordinate sparse contraction (ABI v5).
- [x] Optional Linux subprocess containment across current dev6 native operation families, timeout and transfer rejection tests, actual CPU/AS limit harness.
- [x] Initial concurrent native smoke tests (256 tasks across eight threads).
- [ ] Rust core and versioned ABI consumer; differential testing against native and reference code; toolchain lock.
- [ ] Stress actual native kernel exhaustion, audit parent/worker allocations, stronger security isolation where necessary, byte-level live-memory and GMP allocation accounting.
- [ ] Native search-exhaustion stress and general DAG optimisation.
- [ ] Zero-copy or batched interface, fuzzing, broader concurrency, portability and native package build/distribution.
- [ ] Competitive performance benchmarks with reproducible baselines; no unsupported speed claims.

## G1 — Mathematical fidelity
- [ ] Review original ETG/ATG and adelic manuscripts; map definitions, hypotheses, propositions and status to implementation spec. No implicit unproved assumptions.
- [ ] General typed tensor IR and tensor-network planning, advanced sparse layouts and comprehensive resource bounds; integrate dense/sparse contraction primitives.
- [ ] ETG: higher-dimensional mean-width estimates with error bounds; shared-index instances and negative controls; explicitly separate conjectures from theorems; general Euclidean spectrum scope.
- [ ] ATG: finite fields, modular matrices, integrate bounded SNF and rational reconstruction, valuation-aware tensor examples, extend integral ring arithmetic to precision-propagating p-adic field semantics; general arithmetic tensor geometry scope.
- [ ] Adelic comparisons only for proven or explicitly conditional tensor families; certificates and independent review.
- Gate: small independently calculated fixtures, property tests, rejection of out-of-domain inputs, exact certificates where possible.

## G2 — Representation and optimisation
- [ ] Tensor-network graph and contraction planning with memory and arithmetic costs; deterministic fallback.
- [ ] Representation equivalence and cost-aware arithmetic-domain selection (conversion and reconstruction included).
- [ ] Adaptive topology and representation discovery across dense, sparse, tensor-network, modular, geometric and exact rational representations.
- [ ] Quantum-inspired complex state evolution and structured search; compare against classical baselines.
- [ ] Computational operator discovery, cross-domain algebraic invariants, bounded search and verification; recurrent representation refinement.
- [ ] Hardware-calibrated data movement and geometry cost models; do not identify theoretical geometry with measured energy or latency.
- [ ] Compare conventional planning with ETG, ATG, combined and negative-control features on frozen workloads.
- Gate: correctness parity, compilation overhead and resource measurements against strong baselines; no promotion without incremental benefit.

## G3 — Compiler/runtime
- [ ] Rust-native core and differential tests; toolchain lock and reproducible builds (foundation work starts before G1).
- [ ] Typed MLIR dialect, verifier, passes and lowering to existing CPU/GPU backends.
- [ ] Certified numerical error and exact semantics contracts; compositional Lean/SMT checks where applicable.
- [ ] Runtime resource budgets, profiling, deterministic plan provenance, safe fallback and versioned API.
- [ ] Optimised native kernels, SIMD/GPU backends and C++ LLVM/MLIR integration where measured benefit justifies them; Python remains interface/reference, not required for native execution.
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

## Deferred performance research — P01–P12
See [Performance research and optimisation roadmap](docs/PERFORMANCE_RESEARCH_ROADMAP.md) for quantitative examples, benchmark protocol, baselines, ablations and caveats. Retained for later; no change to current promotion gate.
- [ ] P01 Import and verify full native foundation; resolve known in-scope limitations before stage promotion.
- [ ] P02 Implement byte-level resource accounting and safe native interfaces.
- [ ] P03 Establish native performance and peak-memory baselines before adding research optimisers.
- [ ] P04 Benchmark sparse/dense format crossover and automatic representation selection.
- [ ] P05 Benchmark joint arithmetic/memory planning against strong contraction planners, including search overhead.
- [ ] P06 Evaluate bounded modular arithmetic and rational reconstruction against direct exact arithmetic.
- [ ] P07 Specify and validate theorem-level ETG/ATG/adelic semantics; isolate their incremental contribution.
- [ ] P08 Implement adaptive arithmetic/representation selection with equivalence certificates and bounded search.
- [ ] P09 Calibrate geometric costs against measured memory traffic, latency and energy.
- [ ] P10 Benchmark compiler optimisations; only then justify custom ISA, assembler and FPGA work.
- [ ] P11 Validate integrations with SCIENTIA-X, APEDP, neural networks and quantum simulation on independent workloads.
- [ ] P12 Report competitive results, limitations, negative results and reproducibility evidence before any superiority claim.

## Promotion
See [LIMITATIONS.md](LIMITATIONS.md) for the open implementation limitations and separately tracked blockers. Keep the current foundation gate open. Local dev7 verification: 84 passing test methods (dev6: 78), not a proof of completeness or competitive performance. No new tests executed for this documentation change.

Local validation and import workflow: [DEV7_LOCAL_VALIDATION.md](docs/DEV7_LOCAL_VALIDATION.md). Source import is complete (43 files); exact-head CI and foundation promotion remain open.

Dev8: 88 local tests passed; all eight modified source/test blobs match local validation. Previous dev7 remote CI passed on 67eebbbc; dev8 exact-head CI passed (run 49422195693). See [DEV8_VALIDATION.md](docs/DEV8_VALIDATION.md).

Dev9: 92 local tests passed; five source/test/package blobs matched local validation. Dev9 exact-head CI passed (run 49423994958). See [DEV9_VALIDATION.md](docs/DEV9_VALIDATION.md). Full byte accounting remains open.

Dev10: 96 local tests passed; all six modified source/test/package blobs matched local validation. Dev10 exact-head CI passed (run 49425183985). See [DEV10_VALIDATION.md](docs/DEV10_VALIDATION.md). Complete allocation accounting remains open.

Dev11: 101 local tests passed; seven changed source/test/package blobs matched local validation. Dev11 exact-head CI passed (run 49426122766). Full-default-limit stress, fuzzing and complete allocation accounting remain open. See [DEV11_VALIDATION.md](docs/DEV11_VALIDATION.md).

Dev12: 108 local tests passed; verified source/test/build/benchmark blob hashes, prior dev11 exact-head CI passed. [All 17 categories audited](docs/FOUNDATION_LIMITATION_AUDIT.md); [validation](docs/DEV12_VALIDATION.md); [mathematical scope](docs/MATHEMATICAL_SCOPE.md). No blanket closure or stage promotion.
