# AXIOM-GTC — Master TODO and research gates

[Sustained inference, resident 6.9B and training validation](docs/SUSTAINED_VALIDATION_2026-12-18.md) records the latest measured results and remaining acceptance gaps. See the [earlier workload checkpoint](docs/WORKLOAD_VALIDATION_2026-12-18.md) for the previous baseline.

**Earlier continuation checkpoint (2026-12-17):** [consolidated implementation state, evidence and acceptance criteria](docs/CURRENT_STATE_2026-12-17.md). Current priority is fresh exact-head integration, broader quality-admitted runtime evidence, wider factor adaptation, and bounded mathematical certification. Historical items below are retained; they are not the current release status.

Status: 2026-12-15. All historical TODOs retained; [x] means a bounded implemented requirement, not completion of an entire research area. Reference baseline dev12 is on stage/master. Further reference releases use the finite G0 release gate. Prior development evidence is linked from PROGRESS.md.

## G0 — Reference foundation
- [x] Exact integer/rational matrix multiplication and optimal chain planning, with scalar work budget.
- [x] Rational valuations and p-adic norms, coprime CRT with canonical reconstruction.
- [x] Planar shared-index convex-hull cost, degenerate geometries and input validation.
- [x] Local test suite and deterministic controls; CI configuration.
- [x] Initialize private GitHub repository and master/stage/feature branch structure.
- [x] Import complete local source, tests, historical progress and validation logs; reconcile with GitHub documentation without overwriting it (source commit `e892e1c`, all 43 Git blob hashes matched).
- [x] Dev12 exact-head CI: Python 3.10–3.13 and Rust interop passed.
- [ ] Configure branch protection for stage/master.
- [ ] Select distribution license and record provenance of mathematical claims.
- [ ] Independent review (external dependency tracked separately).

## G0/G1 — Reference hardening
- [x] Bounded adaptive dense/sparse plan, independent Smith certificate verification, exact-source p-adic refinement and coarse native higher-dimensional mean-width bounds (dev12).
- [x] Bounded integer dot direct/modular selection with inferred CRT bound; scalar rational product formula check, not general adelic tensor comparison.
- [ ] Tight normalized geometric price bounds and proposition-level ETG/ATG/adelic verification; full-default native exhaustion witness. Rust interoperability CI passed.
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
- [x] Bounded Rust checked kernel and versioned ABI consumer; pinned toolchain and interop CI.
- [ ] Broader Rust core only if profiling and comparative evidence justify it; defer duplicate implementation.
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
- [x] P01 Import and verify the bounded native reference baseline; stage/master populated.
- [ ] Maintain the finite release gate for subsequent candidates; track broader limitations independently.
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

## Release and focus

- [x] Record finite [G0 release criteria](docs/G0_RELEASE_GATE.md) and actual reference scope.
- [x] Freeze sparse benchmark and compare exact small-integer results with SciPy CSR and Python-int oracle; retain negative results.
- [x] Reuse native sparse projections and ordered insertion without ABI bump; local 108-test suite passed.
- [x] Review follow-up exact-head CI (49429609022) passed; stage/master promoted to 0bbdcb9.
- [x] S01/S02/S03/S04 (bounded scope): profile sparse Python boundary; certified int64 fast path with internal compressed row indexing, reusable row accumulators and validated canonical decoding; 113 tests passed, same frozen benchmark 1.45–2.98x faster than previous rerun.
- [x] Integer sparse optimisation exact-head CI passed (49431985712).
- [x] S05/S06 bounded binary CSR extension: reusable typed input and typed caller-owned output, compatible ABI 10, 119 tests and both frozen benchmark scopes.
- [x] Binary CSR exact-head CI passed (49433930949).
- [x] Structural work preflight, certified removal of redundant live-entry accounting, adaptive dense/sparse row kernel and validated bulk Python conversion (121 local tests); new matched warm benchmark with two added cases, 360 oracle-matched samples.
- [x] Adaptive row candidate 21abd163 exact-head CI passed (49435655097); promoted to stage/master.
- [x] Tighter structural output bound, bitset row emission and empty-product fast path; 500 isolated differential cases plus budget variants; eight native A/B median improvements.
- [x] Bitset candidate exact-head CI passed (49452085190).
- [x] Certified direct output and empty-offset validation; isolated native A/B, 500 differential cases and sanitizer smoke. Scratch cache experiment rejected for performance regressions.
- [x] Direct-output exact-head CI passed (49453245439).
- [x] Reusable bounded symbolic CSR schedule and typed context-manager API; 500 patterns / 1500 changed-value oracle comparisons, 216 timing records, up to 2.78x repeated native execution gain.
- [x] Reusable plan exact-head integration CI passed (49454212562).
- [x] Accelerate symbolic preparation using adaptive bitsets, bounded reservations and zero-work bypass; aggregate safe numeric validation; 288 timing records and 1500 changed-value oracle comparisons.
- [x] Optimized preparation exact-head CI passed (49455275585).
- [x] Native right-associated CSR chain-vector action; 500 seeded and 320 concurrent chain oracle comparisons; 144 timing batches, 3.46–9.59x on nonempty cases versus successive CSR calls.
- [x] Chain-vector action exact-head CI passed (49456094256).
- [x] Adaptive chain validation, borrowed input, one scratch allocation and direct certified final vector; 270 matched native/SciPy timing batches and 820 oracle cases; 1.11–1.83x nonempty gains over previous native chain.
- [x] Adaptive chain exact-head CI passed (49457320836).
- [x] Owned immutable prepared numeric chain descriptors and compact hypersparse rows; 2,320 exact oracle cases, 432 timing records including preparation, twelve prepared medians below unplanned and same-run SciPy.
- [x] Prepared numeric chain exact-head CI passed (49458210143).
- [x] Batched prepared-chain execution with guarded runtime AVX-512 and portable fallback; 504 timing records, 12,575 vector oracle comparisons and 320 concurrent batches per build.
- [x] Batch candidate exact-head CI passed (49459547473).
- [x] Compact intermediate dependency remapping and runtime four-lane AVX-512VL; all twelve four-vector medians improve, mixed single/16-vector results; isolated portable/SIMD correctness and sanitizers.
- [x] Compact/SIMD exact-head CI passed (49460755292).
- [x] Fixed-coordinate projected chain endpoints, native coordinate query and typed Python interface; isolated projected/dense/SciPy A/B and portable/SIMD correctness.
- [x] Projected endpoint exact-head CI passed (49462161319).
- [x] Certified zero propagation and compact intermediate row pruning, original arithmetic/work bounds and endpoint maps preserved; isolated SIMD/portable tests and same-layout A/B.
- [x] Zero-pruning exact-head CI passed (49463110010).
- [x] Adaptive pruning preparation, cached exact stage bounds and runtime 32/64/128-lane SIMD; matched same-layout A/B and expanded portable/SIMD oracle tests. Wide4096/4 improved against immediate predecessor.
- [x] Adaptive-pruning exact-head CI passed (49464319734).
- [x] Certified compact int32 scratch and SIMD for eligible large batches; matched 924 timing records, full isolated oracle and sanitizer checks. Rejected inconsistent modular and OpenMP experiments.
- [x] Compact-i32 exact-head CI passed (49465641689).
- [x] Masked-tail SIMD for arbitrary counts >=5 (existing fixed paths retained), fixed 24/48/96 specializations and certified int32 prefixes with one widening transition; 672 final timing records and all-count differential/sanitizer coverage.
- [x] Mixed-width exact-head CI passed (49467842133).
- [ ] Reusable workspace, narrowing after wide stages, full Python/packing, physical memory, independent benchmarks, direct pre-prune wide4096 comparison and general sparse matrix chains.
- [ ] S05/S06 remaining: general rational/tensor binary paths, adaptive workspace choices, optimize COO materialization and prepared API, measure allocation costs; pre-freeze new larger/rational/hypersparse cases. See docs/SPARSE_BENCHMARK.md.
- [ ] Profile native sparse path and reduce serialization, key allocation and conversion overhead; larger and rational frozen holdouts before tuning. Do not add unrelated primitives or bump ABI for compatible changes.
- [ ] Complete C++ readability cleanup and split translation units incrementally; prime validation repeated-cost optimisation and independent regression checks.
- [ ] Competitive external comparisons and measured memory model remain open (N01/N07/N08).

See LIMITATIONS.md and PROGRESS.md. All G1–G6 and P01–P12 goals remain distinct from the private G0 reference-release criteria.

## Repeated sparse contraction continuation

- [x] G2/S05 bounded slice: prepare fixed coordinate patterns for repeated exact full or requested-output contraction, with structural work, output and packed-index caps.
- [x] G2 scoped projection: reuse a values-only execution view that checks only participating coefficients; maintain a separate all-input-checked API.
- [x] N08 validation: compare the prepared selected path against full Python/native and a cached requested-output baseline; report setup, retained payload, Python allocation peak and process RSS separately. See [measurements and remaining limits](docs/PROJECTED_SPARSE_PLAN.md).
- [x] G2/N01 opt-in native packed projector with bounded signed-word accumulation, exact fallbacks and matched timing/peak memory evidence.
- [x] G2/N08 stream selected plans directly without parent term/coordinate buffers; benchmark setup and separate traced memory from process RSS.
- [x] G2/N01 opt-in measurement-based reuse selector: compare setup and warm ranges with observed-byte gates; validate against held-out coefficient frames including rational and word overflow.
- [x] G2/N01 topology-bound reusable profile bundles: prove byte/decision replay in a fresh process, reject stale scope/clock, and account for lookup plus identity cost.
- [x] G2/N01 public Matrix Market sparsity pilot with an exact-for-fixture SciPy competitor, held-back coefficient frames and opt-in strict improvement versus an explicitly profiled default.
- [x] G2/N01 opt-in canonical coordinate matmul preparation bypasses coefficient-object construction; preserves exact per-output fold order and measures setup separately from warm execution.
- [ ] G2/N01 independently validate reused profiles on representative caller patterns and compare memory/energy/persistent-byte trials before any change to defaults. Retain checked and full fallbacks.
- [ ] G2/S05 extend tested contraction chains without materializing unused intermediates, preserving an executable exactness and allocation contract. A binary projection is not a general fused tensor-network compiler.

### Model-size pilot — frozen quantized inference
- [ ] Pick a real frozen quantized layer. Test for exact structure first and keep the original dense encoding if the exact certificate fails or the factors do not save bytes.
- [ ] Serialize verified factors plus all required scales, zero points, denominators, and metadata. Compare actual layer and full-checkpoint bytes with a matched dense quantized baseline and verify bit-identical quantized outputs after reload.
- [ ] Execute directly from the saved factors without rebuilding dense weights. Measure cold load time, setup and conversion, peak RAM, and inference latency against an optimized integer baseline, including break-even reuse.
- [ ] Evaluate approximate low-rank compression separately, on held-out task accuracy as well as size and latency. Do not treat approximation as the exact path or extrapolate a per-layer entry count to whole-model storage.

### Quantum circuit simulation pilot (P11)
- [ ] Define a bounded ideal small-circuit reference with complex amplitudes, a declared gate set, qubit ordering, and exact or explicitly bounded numerical semantics for interference, normalization, and measurement probabilities.
- [ ] Compare dense state vectors, sparse states, and factored tensor-network (matrix product state) representations. Charge conversion and contraction costs, avoid full materialization on the factored path, and fail closed or fall back within a memory budget when intermediate representations grow.
- [ ] Verify against an independent established simulator on product states, low-entanglement circuits, and high-entanglement controls that stress the compact representation. Measure wall time, peak memory, and maximum qubits simulated at matched accuracy; report exact and approximate runs separately.
- [ ] Keep the pilot opt-in. Do not equate state-vector sparsity with low entanglement or claim general quantum speedup from benchmark-specific savings.

## Geometry implementation continuation

See the [source-to-code map and acceptance gates](docs/GEOMETRY_IMPLEMENTATION_GATES.md).
The broader entries below and above remain open unless their full gate is met.

- [x] G1/R05 bounded slice: exact segment-normalized radical widths for affine rank 0–2, certified diameter/tree/box and planar-projection enclosures above rank 2, and finite shared-index prices.
- [x] G1/P06 bounded slice: rational dot by denominator clearing and signed CRT; independently replay residues and the uniqueness bound.
- [x] P06/N09 capacity pilot: cross coefficient width with vector length, compare direct/modular/auto with FLINT and a Python exact oracle, and publish rejections and conversion-inclusive losses.
- [x] R05 finite layout slice: certify the sum of geometric prices on the same explicit shared-index network across fixed placements; only select when intervals strictly separate.
- [ ] R05 tighten nonplanar enclosures beyond the current plane/tree/box intersection; integrate the price with typed contraction planning and measure paired conventional-price/Euclidean-price ablations.
- [x] P06/N09 reusable binary exact-integer dot pilot: compare GMP fused integer arithmetic, old rational tensor path and FLINT with packing and reuse measured separately.
- [x] P06/N09 separate mixed-width/repeated-right experiment documents the fixed-width cost and baseline losses.
- [x] P06/N09 compact variable-width and sparse-support packing with exact matched one-sided/both-side benchmarks, including indexed Python, FLINT and separate memory probes.
- [x] P06/N09 bounded streaming preparation for full-support compact operands; byte-for-byte old-format replay and measured arithmetic parity.
- [ ] P06/N09 validate caller-specific route decisions on actual data; mixed-width one-shot compact preparation still trails FLINT. Compare all routes and measure energy before changing defaults.
- [ ] P06/P08 evaluate rational certificate overhead and a measurable arithmetic selector, without treating CRT work counts as wall time.
- [ ] R04/R06 map the precise theorem hypotheses to independently checked finite tensor/place/height examples; preserve the distinction between local certificates and asymptotic or adelic conclusions.

## Active research — R01–R10
See [Strassen, ATG and proof-producing discovery](docs/STRASSEN_ATG_DISCOVERY.md) for sources, exact contracts, reproducible pilot, and acceptance gates.
- [x] R01/R02 pilot: exact finite bilinear coefficient checker; known seven-product Strassen identity and non-neural three-product convolution rediscovery; 105 corruption controls and search exhaustion.
- [x] R01 bounded dense local-map restriction verifier over Q and prime fields; exact coefficients, shape and work checks, malformed controls (research module).
- [x] R01 bounded dense rank-one decomposition verifier over Q and prime fields; empty-sum, corruption and malformed controls.
- [x] R01 bounded sparse restriction and rank-one decomposition certificates with exact implicit-zero checking and aggregate work/storage limits; strict versioned ASCII JSON ingress for both schemas (exact-head CI passed: 49472958863).
- [ ] R01 production parser review, independent verifier audit, compressed map formats and physical memory isolation.
- [ ] R02 deterministic budgeted identity search, cost and independent holdouts.
- [x] R03 exact field-aware rank for a specified nontrivial bipartition over Q or bounded prime fields.
- [x] R03 canonical all-cut enumeration with aggregate work preflight and finite rank/subrank bounds; tests for field-specific rank, witnessed monotonicity, direct sums/products and equal-invariant GHZ/W fixtures; exact-head CI passed (49471356437).
- [x] R03 explicit diagonal restriction subrank certificate and 2x2x2 determinant-pencil discriminant obstruction (zero/nonzero); exhaustive F2 local invertible-map test fixtures; exact-head CI passed (49471912926).
- [x] R03 deterministic induced-coordinate diagonal subrank discovery with replayed witnesses, distinct exhaustion status, and exhaustive 256 binary support fixtures (exact-head CI passed: 49472958863).
- [x] R03 bounded sparse cut rank over Q and prime fields with fill-in, work and coefficient-growth safeguards; local reference tests and exact-head CI passed (49473899504).
- [x] R03 bounded non-coordinate matrix subrank witnesses with sparse exact replay over Q and prime fields; local controls and exact-head CI passed (49474503568).
- [x] R03 bounded order-three mixed-map witnesses for subrank two from coordinate 2x2x2 blocks over small prime fields; local orbit/replay tests and exact-head CI passed (49475023025).
- [x] R03 rational order-three mixed-map witnesses for subrank two from coordinate 2x2x2 blocks; bounded exact determinant roots and replay passed exact-head CI (49480178385).
- [x] R03 support-indexed order-three block pruning, explicit candidate/work counters, and matched local Python timing on four constructed Q/F31 controls; exact-head CI passed (49483961055).
- [ ] R03 non-coordinate subrank witness search beyond coordinate 2x2x2 blocks, larger target dimensions and higher-order tensors; higher-dimensional spectral invariants and independent differential review.
- [x] R04 finite exact decomposition, dyadic denominator, divisibility and squared rational Frobenius residual checks; valid and perturbed witnesses; intermediate decomposition addition cap.
- [x] R04 bounded canonical shared-index product construction, crossing-rank verification, finite robust cut-rank theorem hypothesis check, exact outward-rounded dyadic log bound and independent observed rank; exact-head CI passed (49471912926).
- [x] R04 bounded sparse shared-index products, two-error hypothesis checks and cut-rank replay with 120 dense-reference fixtures and hypersparse exact controls; exact-head CI passed (49484609657).
- [x] R04 strict version-1 JSON ingress for bounded rational shared-index cut-bound replay.
- [ ] R04 independent theorem-proof audit, broader sparse layouts and independent schema review, and theorem-level differential validation; no asymptotic inference.
- [ ] R05 ETG normalized geometric cost and conventional-planner ablations.
- [ ] R06 explicit adelic domains, heights and comparison hypotheses.
- [ ] R07 primary absolute-shtuka definition and ordinary/local comparison (source-dependent).
- [ ] R08 pinned Lean semantic bridges and independent proof replay.
- [ ] R09 proof-producing IR, certified lowering and bounded discovery feedback.
- [ ] R10 independent competitive evaluation and optional downstream interfaces.

## Scalar multiplication follow-up
- [x] Opt-in bounded scalar GMP API with configurable input/product bit ceiling, canonical binary transport, singleton duplicate-product removal and cheap sufficient multi-term admission check (CI validation required).
- [ ] Matched scalar old/new, direct GMP, Python and FLINT benchmarks; isolate validation, conversion and arithmetic; determine crossover thresholds before automatic dispatch or persistent operand reuse.
- [ ] Independently review sub-n-log-n integer multiplication primary proofs and computational model; prototype only justified finite Fourier/convolution components, certify exactness and compare against GMP. No theoretical speed or implementation claim before evidence.
- [ ] Resource-contained large scalar worker and physical memory/energy evaluation; do not silently expand tensor or dot limits.

- [x] Scalar unsigned 128-bit word-size route, conditional direct GMP limb export, and isolated exactness/old-new timing pilot; full-repository CI and independent performance validation required.

- [x] Opt-in immutable GMP scalar operand handles, deterministic close/concurrency ownership, same bit and logical byte limits, local native differential cases; full exact-head CI required.

- [x] Reproducible rotated scalar ABI pilot across 13 widths with Python oracle, optional FLINT, old/new singleton and preparation-inclusive/reuse comparison. Keep automatic backend dispatch disabled pending full API and independent calibration.

- [x] Bounded eight-limb mpn stack route, word bit scans and equal-magnitude squaring; native paired pilot, portable and independent exactness checks. Keep large unrelated route unchanged; investigate regression/noise on dedicated host before expanding stack threshold.

- [x] Scalar transport-limit ABI wrappers, scoped restoration, old-library fallback without planner round trips, explicit caller-selected Python/native crossover; isolated wrapper A/B and exactness checks. Full API holdouts and FLINT crossover calibration remain open.

- [x] Opt-in bounded fused native scalar product tree, word-sized leaf arithmetic, count-balanced recursion and aggregate exact input/final output validation; independent isolated balanced/sequential/portable checks and local paired performance pilot. Full API/weighted-width/FLINT/physical-resource holdouts remain open.

- [x] Adaptive byte-weighted scalar product trees with identity pruning and checked word grouping; opt-in 1..4-worker execution with bounded fork size and join before publication; local native/portable exactness, mixed-width and parallel pilots. Keep one worker default; full wrapper, physical resources and independent calibrated worker-selection remain open.

- [x] Opt-in fixed-width signed int64 transport, immutable reusable bytes, checked unsigned word grouping and balanced GMP product; local native/portable correctness and paired ABI pilot. General variable-width compact transport, native reusable scratch, persistent worker pool and full API/FLINT/physical resource holdouts remain open.

- [x] Optional contiguous length-framed arbitrary-width packed product, immutable reusable Python payload, worker-aware native validation and scoped byte limits; isolated paired and native/portable correctness pilot. Retain the pointer API for prepacked and low-overhead paths; reusable native scratch/worker pool remain open.

- [x] Opt-in reusable signed-int64 product workspace with depth scratch and output-buffer reuse, exact power-of-two extraction, owned lifecycle and differential native/portable pilot. General arbitrary-width/parallel scratch, physical memory and independent full API calibration remain open.

- [x] Opt-in arbitrary-width framed workspace, low-zero-byte/bit extraction, bounded scratch reuse, exact validation and isolated paired native/portable pilot. Parallel reusable scratch, worker pools, calibrated dispatch and independent full API/resource comparisons remain open.

- [x] Opt-in exact repeated-factor grouping (adjacent compression, deterministic nonadjacent equality, exponentiation and bounded weighted merge tree), native/portable differential and regression checks, isolated matched pilot; keep default ungrouped. Parallel workspace, automatic structure-aware dispatch, independent resource and full API benchmarks, sparse polynomial and new integer-multiplication research remain open.

- [x] Opt-in bounded structure-aware wide workspace dispatch between ordinary and exact grouped modes; native/portable oracle and paired three-arm pilot. Retain explicit modes/default; sampling thresholds need independent holdouts; parallel reusable scratch, compressed exponent transport, sparse polynomial multiplication and physical resource measurement remain open.

- [x] Explicit compressed factor/exponent product transport with expanded factor ceiling, canonical record validation, binary/sign extraction and weighted exact exponentiation; isolated native/portable oracle and paired pilot. Keep explicit; parallel workspace, physical resources and independent full API calibration remain open.

- [x] Opt-in sparse-binary single-product route: bounded set-bit detection, exact shifts/additions, unchanged default dense route, native/portable independent admission and matched ABI pilot. Further sparse/dense crossover calibration, signed-digit representations, sparse polynomial arithmetic and theoretical multiplication research remain open.

- [x] Opt-in signed binary-run scalar multiplication, bounded exact run detection and cheaper-operand selection, descending Horner shift/add/subtract, isolated native/portable oracle and paired three-arm benchmark. General signed-digit minimization, independently calibrated thresholds, full API/resource comparisons and theoretical multiplication research remain open.

- [x] Opt-in bounded signed sparse-by-sparse direct convolution, exact carry and signed subtraction, native/portable oracle and paired pilot. NAF minimization, cheaper fallback probes, independent crossover calibration and full API benchmarks remain open.

- [x] Bounded NAF term extraction in opt-in convolution route, reuse detected terms across dispatch, no duplicate scans, native/portable oracle and paired pilot. Independent calibration, compressed sparse operands, sparse polynomial work and full API/resource comparisons remain open.

- [x] Explicit compressed NAF operands (up to 16 terms each), exact width admission, direct 256-pair convolution with dense output, isolated native/portable oracle and paired pilot. Compressed native result representation, independent calibration, sparse polynomial work and full API/resource comparisons remain open.

- [x] Bounded native compressed NAF output and multiplication-only chains (256 terms, 65536 pairs per call, 1000000 chain pairs), no dense materialization, reusable sparse workspace, exact sparse polynomial convolution (int16 inputs/int64 results) and optional 1..4 workers. Independent local native/portable oracle and paired pilot. General unbounded sparse closure, polynomial chains with wide coefficients, production calibration remain open.
- [x] Adaptive wide GMP workspace with lazy reusable per-worker scratch, byte-weighted partitions and joined worker execution; local native/portable oracle and paired pilot. Persistent pool, independent physical-resource/full API measurements remain open.

- [x] Finite exact radix-two/grid NTT and base-256 integer multiplication experiment; 344 direct-DFT/Python-oracle checks, negative timing result documented, separate research module. Primary model boundary and proof-to-implementation gates recorded in docs/FOURIER_MULTIPLICATION_RESEARCH.md.
- [ ] Actual geometric coded Fourier motifs, proof-scope replay, tape-model implementation and independent asymptotic audit; no general sub-n-log-n multiplier implemented. Native dense performance comparison and calibration remain open.

- [x] Source-pinned finite binary predictor/Hermite repair and geometric rectangle coefficient certificates from family 379; 568 local basis/random/identity checks. Full shared-query pencil, recursive geometry and sub-n-log-n tape algorithm remain open.
- [x] Borrow-aware explicit dense decode and matched optimized prior power/convolution chain baseline; 131143 local decode checks. Full API/independent host comparison remains open.

- [x] Opt-in tagged hybrid sparse/dense integer output (4096 NAF terms, 1M pairs per product, balanced bounded chains) and lazy persistent worker lanes in sparse and wide workspaces. Existing strict 256-term API unchanged. Local hybrid/legacy native+portable regression; independent full API/resource comparisons pending.

- [x] Exact arbitrary-precision multivariate integer polynomial values and multiplication (up to 16 variables, explicit configurable logical limits); adaptive balanced Kronecker packing or dictionary sparse convolution; output supports repeated products. 600 local oracle/control checks and full Python method pilot. Rational/other rings, native arbitrary-coefficient acceleration and independent calibration remain open.

- [x] Actual finite shared-query Fourier pencil: binary four-label Gram directions, charged rectangles, free endpoint sharing and independent spectral reference; 1054 local basis/random checks. Small instance costs more pair calls than direct execution. Large parameter synthesis, recursive scheduling and tape complexity proof remain open.
- [x] Persistent lanes lifecycle/exception drain pilot (508 checks), retained-thread and post-close observation, matched old/new isolated parallel timings. Larger wide cases regress on this host; no universal speedup; explicit worker choice retained.

- [x] Reproducible fresh-process public scalar API and independent GMP/FLINT adapter comparison, CPU/RSS and optional readable RAPL domain energy. Dedicated GitHub Actions evidence workflow. Actual run evidence, independent dedicated-host reproducibility and per-process attributable energy remain separate requirements.

- [x] Opt-in dense-to-sparse bounded recompression and mixed signed-Horner hybrid multiplication; 15048 isolated native/portable exactness and prior regression checks. Dense probe overhead, sparse work calibration and retained output buffer memory remain open.

- [x] Affine-lattice Kronecker support normalization (common monomial offsets and per-axis gcd strides), optional existing native scalar backend, 640 local oracle comparisons. Native adapter pilot measured 8 matched cases; full wrapper integration CI separate. Small compact input normalization overhead and independent FLINT polynomial comparison remain open.

- [x] Finite shared-pencil precomputed coordinates and parity-aggregated free routes (32 to 28 pair calls); stronger factored direct baseline (16 calls), 2148 exact local comparisons. Geometry remains slower than factored direct; general recursive construction and proof verification remain open.

- [x] Tested and rejected a reduced-lane sparse scheduling heuristic; negative paired results documented, no production change. Persistent scheduling calibration remains open.

## Neural arithmetic research (new workstream)

- [ ] Benchmark exact structured integer convolution versus SciPy direct/FFT, NumPy and textbook convolution; distinguish linear convolution from CNN cross-correlation.
- [ ] Compare equivalent PyTorch and TensorFlow CPU/GPU convolution, quantized INT8/INT4 inference, sparse and low-rank/tensor-factorized layers, transformer linear layers and attention.
- [ ] Discover exact weight structure in real trained models, with lossless compression, representation cost and preprocessing included. Evaluate approximate alternatives separately with accuracy tolerances.
- [ ] Measure inference latency/throughput, model bytes, peak memory, energy, accuracy and training/backpropagation separately; independent held-out workloads and device-specific baselines. No neural-network superiority claim before matched evidence.
- [x] Exact-size native-owned hybrid output and arbitrary-precision native multivariate sparse convolution, existing packed route retained. 2698 local native/portable checks. Public wrapper CI and matched performance evidence separate.

- [x] Optional host-calibrated sparse worker profiles for 128/192/256 equal term counts; synthetic training and independent holdout medians, fallback one worker. Wide GMP and other workload calibration remain open.
- [x] Generalized finite binary count-prediction/Hermite repair for up to seven queries and bounded matrix-root pencil L^b=pI, 304 exact comparisons. General shared-query recursion and tape proof remain open.

- [x] Initial optional NumPy sparse-tap exact int64 convolution prototype; 100 local oracle checks and six matched synthetic CPU cases against NumPy, SciPy direct/rounded FFT and PyTorch float64. Full trained-model, optimized quantized/GPU, TensorFlow, attention and training evaluations remain open; see docs/NEURAL_ARITHMETIC_RESEARCH.md.
- [x] Dedicated Linux validation script and protocol for host provenance, GMP/FLINT public API, peak RSS/CPU, optional hardware energy and worker calibration. [ ] Actual independent dedicated-host measurements and energy evidence; unavailable here.

- [x] Native CPU grouped INT8 1D/2D/3D cross-correlation with stride/padding/dilation, packed INT4 weight linear and INT8 linear; bounded integer accumulators. Optional Torch query-blocked attention with reference gradients. Trained small digits MLP experiment with held-out float vs quantized accuracy; native dense controls lose. Native CUDA, optimized quantized baselines, pretrained transformer/CNN models, TensorFlow evidence, native backward and large model validation remain open.

- [x] Stream nonzero CNN taps without allocating a tap vector; six matched local cases. Add reproducible trained digits CPU benchmark, TensorFlow evidence job and optional Torch CUDA device harness. GPU native kernel, actual GPU measurements, pretrained large model, full native training and energy measurements remain open.
- [x] Wide product worker calibration for distinct caller-selected matched workload/holdout; three local workload classes, exact worker equivalence. General automatic calibration outside these classes and dedicated-host repeatability remain open.
- [x] Compose finite geometric predictor, two-stage matrix-root pencil and Hermite repair on 16x256 independent field inputs (22 selected basis/random exact checks). General recursive construction, proof replay and tape bit-cost algorithm remain open.

- [x] Exact duplicate-row INT4 projection plan with batched token shapes and packed-size admission; CPU FP64 tied linear forward/backward and optional Torch first-order autograd integration, 320 local checks. Synthetic repeated-row speed/size gains, trained digits negative structural-compression control. Arbitrary dense parameter training, native CNN/attention backward, native CUDA and pretrained-model evaluations remain open.
- [x] TensorFlow 2.20.0 grouped CNN exactness/timing evidence, all six cases matched on CI run 50012560220. Optimized quantized/compiled TF baselines remain open.

## PyTorch parity and superiority gate
- [x] CPU runtime AVX2/VNNI exact integer dot, prepared tiled INT8/INT4 projection and bounded patch CNN; SIMD tied FP64 forward/backward; repeated-key prepared noncausal attention. 1258 local native/portable/numerical checks, real small trained model and stronger PyTorch prepared baselines, wins and losses recorded. No blanket superiority.
- [ ] Dense projection and CNN holdouts across shapes/threads/devices, compare PyTorch INT8, optimized oneDNN/FBGEMM and quantized kernels, improve tiled kernels without expanded weight memory penalty; automatic measured dispatch.
- [ ] General causal/unique-key attention matching or exceeding fused SDPA; native CNN/attention backward, arbitrary dense training and optimized compiler/operator coverage.
- [ ] Native GPU kernels and actual GPU benchmarks, pretrained model evaluation (accuracy, throughput, full storage and runtime memory), dedicated hardware and attributable energy. No completion claim without evidence.

- [x] Nibble-packed native runtime INT4 weights with on-the-fly VNNI unpack and portable fallback; native FP64 unique-key and aligned causal attention forward/backward using linear row scratch; bounded static INT4 graph with bias/ReLU/ties-to-even requantization and tiled intermediates. 554 isolated oracle checks. Packed throughput and attention SDPA parity remain mixed/negative; general graph compiler, arbitrary training and accelerator coverage remain open.

- [x] Native grouped FP64 CNN forward/backward (180 local Torch oracle comparisons), shape-specific measured INT4 plan selection with distinct train/holdout, static graph route retained. General autograd, higher derivatives, optimizer/compiler coverage and performance holdouts remain open.
- [ ] Native MPI weighted gradient mean and CUDA packed projection prototypes added under optional accelerator build, MPI two-rank CI smoke queued; CUDA compilation/execution requires real toolchain/device. Full distributed model training and GPU optimization remain open.
- [ ] Local-only pretrained transformer inference harness with eligible INT4 native projections, matched held-out text NLL/perplexity, timing, payload and RSS. Actual large checkpoint, task evaluation, controlled-device/energy evidence remain outstanding.

- [x] Restricted 8/16-row VNNI packed tiles for feature widths <=1024, 52 row-tail oracle checks plus 554 repeated portable/native regression checks. Wider tile candidate regressed at 4096 features and expanded-plan changes were mixed; both rejected. Native MPI two-rank smoke passed in CI run 50026064189, but no full distributed training or scaling claim.

## Hybrid execution roadmap
- [x] H1/H3 bounded CPU Torch-tensor INT4 projection interface and shape-specific native/PyTorch selection (dense and signed-row routes, latency/storage objectives).
- [x] H2/H6 first native attention autograd bridge, CPU contiguous tensor/NumPy shared input and native output interoperability, fused signed gather.
- [x] H4/H5 finite frozen Sequential graph rewrite and exact sign-equivalent INT4 row certificate; no independent trainable parameter tying.
- [x] H7 first-order native attention Q/K/V gradients inside Torch autograd; default SDPA retained. Existing tied gradient bridge unchanged.
- [ ] General operator registry, FX/graph compiler, arbitrary exact factorization discovery, adaptive multi-shape profiles, full training and distributed model integration.
- [ ] H8/H9 device-native hybrid CUDA, transfer-aware dispatch, distributed backend integration and actual GPU/multi-host evidence.
- [ ] H10/H11 pretrained model holdouts, optimized framework baselines, independent dedicated-host runtime memory, energy and performance measurements.
- [x] Isolated native/portable hybrid tests (five methods per build, 96 calibrated plan/third-input cases total), five matched integer and two frozen-model synthetic benchmark cases; CI Torch evidence job added. Negative controls and cold preparation costs retained.

### Extended hybrid integration (H1–H11)
- [x] Bounded rank <=16 exact rational integer factor discovery with modular pivot proposals and full reconstruction certificate, FP64 exact-integer execution within absolute-sum bounds. Multi-shape no-timing heuristic and explicit backend selection, optional factor candidate in held-out calibration. Noncompressible and slower controls recorded. General tensor ranks/irrational factorization remain open.
- [x] Direct validated CPU Torch tensor pointers to packed/expanded native execution; unified linear/convolution/attention interface; first-order native convolution autograd bridge including bias gradient. Frozen trusted FX graph rewrite for Linear in branched graphs. No complete graph compiler or universal latency policy.
- [x] Two local Gloo processes verified weighted gradient reduction, collective rejection and one centralized-equivalent training update. Multi-host/NCCL scaling outstanding.
- [ ] CUDA device-pointer/stream adapter and optional tests implemented; CUDA compiler/device absent locally, physical GPU execution and optimization outstanding.
- [ ] Actual pretrained and dedicated hardware gates remain open; public checkpoint smoke and resource evidence separate from general model, training and dedicated-energy validation.

- [x] Add pinned SmolLM2-135M partial pretrained three-arm smoke harness and isolated child process CPU/RSS/optional domain energy recorder; dedicated CI job. [ ] Review actual checkpoint evidence; full quantization, large models, task holdouts, generation throughput, GPU and dedicated energy remain open.

- [x] Register optional Torch library native attention forward/backward operators with fake shape functions and first-order autograd; eager/fullgraph capture validated on local native and portable CPU builds. Direct-pointer dispatch paired benchmark passed eight cases; broader operator registry, Inductor lowering/fusion and universal speed parity remain open.

- [x] Actual pinned SmolLM2-135M four-projection/32-token CPU smoke retrieved from CI run 50034653343, artifact 17106117353. Identical matched quantized logits, all four routes selected Torch, no extra hybrid weight reduction, 0.31% slower than matched Torch. Quantization quality regressed on the single sequence. Full-model/large-checkpoint/task/generation and dedicated GPU/energy gates remain open.

## Mathematical discovery compiler H12–H25
- [x] H12/H13/H14 bounded exact Kronecker certificate search, independent full-entry reconstruction, block-local rank factors and dense fallback, storage-selected portfolio. General tensor train, hierarchical recursion, arbitrary float and circuit discovery remain open.
- [x] H15 per-row INT4/INT8/FP32 mixed precision with separate calibration/validation inputs and dense fallback if payload is larger; third-input pilot. Real-model sensitivity/quality gates separate.
- [x] H16/H22 side-effect-restricted frozen FX cross-layer sharing and repeated-linear elimination; output and input gradients validated. No silent tying of trainable weights.
- [x] H17/H18 native sequential INT4 graph scheduler, one native call, two bounded INT8 scratch buffers, atomic output; no general arbitrary graph lowering or compressed activation algebra.
- [x] H19 incremental repeated-key causal cache and native whole-prefix causal grouping; exact real-arithmetic semantics within floating tolerance. Unique-key control slower, multihead streaming native KV and real model cache evidence outstanding.
- [x] H21 trainable Kronecker factors forward/gradients and optimizer step; not training independently dense parameters or general graph optimization.
- [x] H23 bucketed sample-weighted gradient reduction, two actual Gloo ranks passed shape and gradient test; no bandwidth/speed or multi-host scaling claim.
- [ ] H20 actual tensor-core CUDA execution and verification.
- [ ] H24 multi-architecture pretrained evaluation, full model/task/generation and independent quality holdouts.
- [ ] H25 dedicated memory/energy and independent performance validation.

- [x] H20 Ampere+ WMMA half-operand/FP32-accumulator packed INT4 prototype and device test, optional Torch CUDA adapter selection; [ ] actual compile/device oracle, tensor core performance and memory validation.
- [x] H24 two pinned public pretrained architecture evaluation harness (SmolLM2-135M, Pythia-70M), row-wise uniform INT4 vs adaptive mixed vs FP32, distinct calibration/admission/evaluation texts. [ ] retrieve new actual CI artifacts; full-model/independent corpus and generation benchmarks still open.
- [x] H25 fresh process resource probe per pretrained execution arm, optional measured domain energy path. [ ] actual controlled dedicated CPU/GPU measurements, allocation/RSS attribution, energy, independent benchmark sessions.

- [x] H24 actual two-architecture pretrained partial-weight mixed-precision smoke on run 50041524369, artifacts 17108488309 (Pythia) and 17107789699 (SmolLM2). 59/58 next-token positions, separate calibration/admission/eval sequences. Mixed precision agreement 100%/98.28% vs uniform INT4 91.53%/91.38%; selected-layer payload reduction 74.58%/80.32%, both slower than FP32. Full-model/large benchmark, standardized independent corpus and generation still open.
- [x] H25 retrieve actual per-arm fresh-process peak RSS/CPU/wall evidence. No meaningful peak RSS reduction for partial-model changes, all energy counters null. Dedicated host and independent sessions remain open.
- [x] Preserve original scalar CUDA build; optional GTC_CUDA_TENSOR adds separate Ampere+ library. Hardware execution unverified.


## Coordinated H12–H25 implementation follow-through (2026-12-17)

- [x] Add bounded recursive rank-one certificate search/replay and cross-layer exact row dictionary (source and tests; new-head CI required).
- [x] Add opt-in packed batch ABI, reusable scratch, restricted packed FX lowering, safe plan and meta-skeleton model bundle restoration (source and tests; new-head CI required).
- [x] Add preallocated adaptive CPU KV cache and exact common-support collective (source and tests; new-head CI required).
- [x] Add matched structured training pilot, extended two-model evaluation, isolated checkpoint resource probe and GPU validation script (evidence pending).
- [ ] General TT/Tucker/butterfly/circuit discovery and independent scalable certificates.
- [ ] Calibrated automatic batch dispatch, arbitrary graph fusion, native persistent KV handles and architecture-specific full pretrained compressed loading.
- [ ] Actual GPU execution, standardized large-model evaluation, end-to-end training and multi-host throughput, dedicated energy and memory evidence.


## H26–H40 next-generation programme (2026-12-17)

- [x] Bounded certified shared-subexpression linear circuits, composed integer chains, exact Tucker and permuted TT portfolio, signed Hadamard butterfly (source/test gates).
- [x] Discrete global precision selection, calibrated mixed-plan candidates, exact factored activation algebra (bounded, local proxy only).
- [x] Tiled direct-scatter native CPU kernel with fused bias/ReLU, restricted frozen FX fusion, independent measured route selection and full eligible-projection restore benchmark integration.
- [x] Trainable latent-KV attention and low-rank residual block, exact sparse Clifford-subset simulator and bounded complex MPS (source/test gates).
- [x] Paired CPU evidence harness and pinned Pythia-1B selected-projection benchmark job (new-head validation pending).
- [ ] General nonlinear arithmetic-circuit synthesis, general composable proofs, scalable mixed tensor decomposition and arbitrary graph compiler.
- [ ] Global propagated error guarantees, full compressed activation nonlinearities, large-scale compressed-domain training and architecture quality evaluation.
- [ ] Native GPU fused execution and dedicated hardware benchmarking, external serving-engine comparisons, multi-host and energy validation.

- [x] Add checked native linear circuits, bounded nonlinear polynomial DAG proofs, factored Hadamard operations, retained-memory-aware route selection, latent sequence training and actual competitive CPU benchmark harness (latest evidence pending).
- [x] Pinned 1.012B parameter Pythia pilot passed at 84b8f4d (four selected projections, 24 distinct positions; no whole-model claim).
- [ ] Full-billion-model compressed restoration, general nonlinear graph compilation and actual GPU/multi-host/energy validation; standardized serving comparisons remain separate.

## Consolidation after H26–H40
- [x] Add AOT verified integer SSA compilation, bounded BLAS prefill, global shared scratch and signed Ubuntu-only dependency installation; validation pending.
- [x] Add streaming sharded transformer-body Pythia-1B export and separate-process restoration/quality/resource evidence; validation pending.
- [ ] General mathematical identity discovery, full-model quality gates on standard corpora, faster quantized kernels than external engines, GPU and dedicated energy validation.

- [x] First full Pythia-1B transformer-body sharded restoration passed on 27911ea (64 linears, 256 shards, 79.59% parameter coverage, 24 distinct positions; remaining state dense; slower than FP32).
- [x] Add independently checked rational-function cancellation with original pole guards and sharded residual INT8 comparison (new-head evidence pending).

## H41–H57
See [H41–H57 evidence ledger](docs/h41-h57.md). Bounded prototypes are not phase completion. Remaining: full native transformer scheduling, AMX, broader exact/approximate graph certificates and discovery, standardized full-corpus and quality gates, dedicated llama.cpp comparison, >2B execution, dedicated GPU/energy measurements.

## Native transformer continuation
- [x] Persistent native latent-model prefill and KV decode baseline; tests/benchmark pending.
- [x] Attention, normalization and GELU real-arithmetic bounds; sequential nonlinear shared dictionary.
- [x] Full WikiText-2 workflow, real byte-language-model training and pinned Pythia-2.8B pilot.
- [ ] Native pretrained transformer architecture, fully batched optimized prefill, certified IEEE roundoff, broader accuracy and repeatable dedicated-host speed comparison, actual AMX execution on capable hardware. No claim of completion until evidence.

## H58–H67 implementation ledger
See docs/h58-h67.md. Compiler SSA GCC/Clang/Rust/LLVM benchmark verified; Rust/C++ native latent parity verified. MLIR lowering, bounded superoptimisation, native pretrained GPT-NeoX, factor-preserving attention/normalization, measured kernel dispatch and fused batched native prefill are implemented and pending exact-head validation. Remaining: full pretrained mixed INT4/INT8 native restoration and batched execution, global IEEE/transcendental model proof, reliable accuracy-constrained superiority against ONNX and PyTorch, broader admitted cross-layer dictionaries, actual AMX/GPU/energy evidence on compatible dedicated hardware. Full WikiText-2 small-model evaluation and 2.8B sharded evaluation completed in run 50071469911; larger corpus evaluation remains outstanding.

## H68–H85 evidence ledger
See [H68–H85](docs/h68-h85.md). Exact matrix discovery/recurrence tests passed at 9a3fa04. Native mixed sharded import, global chain precision selection, factor training/collective, CUDA INT8 prototype and dedicated near-7B validation, matched native model evidence and resource selection are implemented; validate exact branch head. Remaining engineering: streaming one-shard native restore, optimized native mixed multi-row kernel and architecture coverage, stronger full-model IEEE/transcendental error proofs, real pretrained joint dictionary and nonlinear approximation admission, actual GPU/AMX/energy and near-7B host measurements, reproducible competitive runtime superiority. No completed phase is inferred from code existence.

## Current corrective continuation
At 32a768f core PR/push both 16/16, native mixed 4/4 completed. Balanced Pythia-2.8B (.02 body, INT16 vocab) passes 95% fixture gate with actual VNNI decode 71.75ms and dense 413.15ms; native non-residual corpus delta .01245, versus .02 research threshold. Vocab16-only passes fixture but fails corpus NLL threshold (.03512). New AVX2 integer fallback, integer prefill, residual corpus gate, exact NTT, rational low-rank discovery, interval sequence reference, full-model static ONNX baseline and adaptive corpus training benchmark are committed; exact-head testing pending. Remaining: faster long-context prefill, repeatable quality-constrained external runtime superiority, actual compiled-native complete IEEE proof, general tensor discovery and large-scale pretrained adaptive training. Hardware blockers GPU/AMX/near-7B/energy unchanged.

### Further validation
Latest competitive Pythia-70M ONNX INT8 wins the 8/64-token prefill and cached decode comparison. Residual-prefill quality passed but performance regressed. New fused integer four-activation tiles and bounded BLAS candidate are separate opt-in routes; benchmark against ONNX and compare on pinned corpus. Native fixed-output rational receipts, modular-rank screening and tiled structure search, and frozen-backbone pretrained factor adaptation have been added. Remaining: full compiled-runtime proof, broader structure discovery, all-model training scaling, repeatable quality-constrained speed superiority, final exact-head tests and hardware-specific evidence.

### Next corrective batch
Added selected-logit projection with unchanged KV coverage, joint fixture/corpus quality admission with source policy identity and actual residual cached decoding, global cross-tile rational factor discovery, multi-layer pretrained adaptation (six MLP projections), and fail-closed/replayable bounded native output certification. Exact-head tests pending. General compiled execution proof and consistent ONNX superiority remain unresolved research/engineering targets; no hardware measurement inferred from code. Do not merge until fresh validation.

### Latest optimisation batch
Cached VNNI correction, vectorized BLAS tile unpack, global convolution discovery and bounded NTT kernel cache/one-prime execution, dense-first factor admission with all-block experiment, and independent integer dot domain proof are implemented. Prior 70M quality policy passes measured corpus gate and has higher fixture agreement than ONNX INT8 but remains slower; do not promote new routes before benchmark admission. Latest CI and experiments remain required. Full compiled-runtime proof, broader structures, full-model training and hardware-specific results remain open.

### Corrective continuation after 4794b07
Validated previous exact-head PR/push 32/32. All fixed-rank pretrained initialization experiments rejected by quality gate. Added activation-RMS weighted storage-aware rank ladder, native FP32 fallback tiles and head-parallel prefill, global Kronecker discovery, conditional native FP32 reduction envelopes and actual dot oracle, held-out quality-constrained ONNX comparison with matched last-logit prefill. Current head validation and measured performance/training acceptance remain open. No unrestricted universal structure search, complete compiled transformer proof, full-model training or hardware measurement claimed.

### Corrective continuation after d12f81e
Prior core PR and push 32/32 passed, but held-out 70M quality policy failed competitive prompt gates. Added opt-in INT16 body ladder and high-quality 70M tier, 64-token native prefill blocks, exact global row dictionaries, composed quantization/roundoff envelopes, and covariance-aware pretrained factor search. Remaining: actual new exact-head tests, held-out model quality and speed, expanded proof of native nonlinear/compiled execution, larger-scale pretrained training, general structure search and hardware evidence. No unmeasured speed/quality result claimed.

### Follow-up after 82cea9c
- [x] Record repeated 12-window INT16 quality-admitted decode results and limits in [current checkpoint](docs/CURRENT_STATE_2026-12-17.md).
- [x] Implement own-precision cached ONNX comparison and longer contexts, native vector-capacity receipt, multi-frequency bounded rotary oracle, lower-rank search across candidate bases, disjoint activation-row holdout checks, final-layer selected-logit dependency pruning and equivalent explicit baseline.
- [ ] Exact-head integration/parity and new matched latency/quality evidence; verify 2.8B jobs and download-retry resilience. No promotion on predecessor CI.
- [ ] Repeatable quality-constrained prefill gains, materially greater pretrained compression, general mathematical discovery/proof, full training, production hardening and hardware evidence remain open as scoped in the checkpoint.

### 2026-12-18 continuation
- [x] Record consolidated previous metric register and exact validation status in [current checkpoint](docs/CURRENT_STATE_2026-12-17.md#continuation-checkpoint--2026-12-18).
- [x] Harden residual-policy transactions and native failure rollback; complete scalar-tail pruning and add native C++ release/ASan/UBSan contract tests.
- [x] Extend exact global dictionary discovery to proportional rows; isolated arithmetic reproduction 12/12 comparisons and 3/3 corruption checks.
- [x] Separate final pretrained validation audit from rank-search windows; report whole-model parameter bytes and reject nonfinite gradients.
- [x] Add fail-closed bounded NeoX output receipts with independent replay and separate within-run competitive selection/confirmation windows.
- [ ] Run exact-head native/sanitizer, model, training and matched benchmark evidence; fix confirmed regressions; no promotion until validation.
- [ ] Materially improve all-workload prefill and pretrained compression with quality admission, expand finite proof/discovery domains, full-model training, physical memory accounting, deployment hardening and hardware measurements. See checkpoint for limits and acceptance criteria.

### 2026-12-18 validation follow-up

- [x] Recover exact repository checkout and run available integrated Linux CPU native and Python validation.
- [x] Reduce proportional dictionary discovery overhead and preserve exact representation on the benchmark comparison.
- [x] Report held-out median/tail performance separately from quality confirmation, without holdout reselection.
- [ ] Execute fresh exact-head CI and actual pretrained held-out performance benchmark; close regressions before promotion.
- [ ] Complete leak, packaging/CMake, optional framework, GPU/AMX and independent near-7B/energy validation on suitable environments.

Evidence and scope: [2026-12-18 validation checkpoint](docs/VALIDATION_2026-12-18.md).
