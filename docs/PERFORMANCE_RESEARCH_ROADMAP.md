> **Current status:** this is the original deferred research plan. The reference baseline has shipped privately; sparse-contraction measurement is now active under [SPARSE_BENCHMARK.md](SPARSE_BENCHMARK.md) and the [finite G0 gate](G0_RELEASE_GATE.md). Historical statements below describe their recording date, not the current branch status.

# AXIOM-GTC — Performance research and optimisation roadmap

Recorded: 2026-12-15. Status: deferred research backlog; revisit after the native mathematical foundation is hardened. This is a research agenda, not a claim of competitive speedup.

## 1. Project identity

- Name: AXIOM-GTC — Arithmetic and Geometric Tensor Compiler.
- Repository: https://github.com/psalmprax/axiom-gtc (private; repository initialized).
- Owner: psalmprax. Stable branch: master; integration branch: stage; active implementation branch: feature/reference-foundation.
- Engine: native Rust / C++; Python interface and independent reference; C ABI. C++17/GMP is the existing local native engine; Rust is planned.
- Description: A native mathematical compiler and computational engine for arithmetic tensor geometry (ATG), Euclidean tensor geometry (ETG), adaptive representation discovery, quantum-inspired computation and hardware-aware optimisation.
- Independent, versioned infrastructure for SCIENTIA-X, APEDP and external consumers.

## 2. Computational reduction — analytical example

Let A be 1024 x 8, B be 8 x 1024, and C be 1024 x 8. Compare conventional dense scalar multiplication counts:

| Execution order | Multiplications | Intermediate elements |
|---|---:|---:|
| (AB)C | 16,777,216 | 1,048,576 |
| A(BC) | 131,072 | 64 |

Arithmetic reduction: 128x; operations eliminated: 99.21875%. Intermediate storage reduction: 16,384x; intermediate elements eliminated: 99.993896484375%. Both orders are equivalent in exact arithmetic; floating-point reassociation requires a numerical error contract.

This is a standard matrix-chain optimisation example, not a new ETG or ATG result, not a wall-clock benchmark, and not a comparison against an already optimised compiler. Actual runtime depends on memory traffic, hardware, precision, arithmetic coefficient size, planning overhead and kernel efficiency. Intermediate storage is not total process memory.

## 3. Sparse tensor experiment — prior local dev6 evidence

The previously reported dev6 sparse experiment used inputs with 10^15 logical elements each and an output with 10^20 logical elements, with two stored output entries and two matching scalar multiplications. A hypothetical dense 8-byte output would occupy 8 x 10^20 bytes (800 decimal exabytes). Sparse coordinate storage avoids allocating this dense array. This does not imply arbitrary tensors of those dimensions are tractable, nor that physical memory or speed was measured. Results depend on sparsity, contraction connectivity, output fill-in and coefficient growth.

The prior local dev6 report recorded 78 passing test methods. These establish correctness only within the tested scope, not speed or memory superiority. This document records prior reported evidence; no new tests or benchmarks were executed for this documentation change. The full local implementation and validation log still need to be imported and checked against the exact GitHub revision.

## 4. Illustrative storage model (saved interactive example)

For a 99,000 x 99,000 matrix with 10% nonzero entries:
- N = 9,801,000,000 logical entries.
- nnz = 980,100,000.
- Dense: 8N = 78,408,000,000 bytes = 78.408 GB.
- COO sparse: 16nnz = 15,681,600,000 bytes = 15.6816 GB.
- Reduction: 5x; savings: 80%.

Assume 64-bit numerical values and two 32-bit coordinates per nonzero, decimal GB, no metadata, indexing structures or allocator overhead. This is not GMP rational storage and exceeds the existing dev6 per-tensor stored-entry limit. It is an analytical model, not an executed dev6 workload.

| Density | Idealised sparse storage (GB) | Dense/sparse ratio | Storage savings |
|---:|---:|---:|---:|
| 0.01% | 0.0156816 | 5,000x | 99.98% |
| 0.1% | 0.156816 | 500x | 99.8% |
| 1% | 1.56816 | 50x | 98% |
| 10% | 15.6816 | 5x | 80% |

General model: sparse/dense = 2*density; storage break-even at 50% in this simplified COO model. Real break-even and runtime crossover must be measured for each format, precision, workload and machine.

## 5. Performance mechanisms

| Component | Computation benefit | Memory benefit | Status / caveat |
|---|---|---|---|
| Rust/C++ native engine | Reduced interpreter overhead | Allocation control | C++ local; Rust planned |
| Tensor contraction optimisation | Fewer operations | Smaller intermediates | Bounded matrix-chain planning implemented locally |
| Sparse tensor computation | Avoid zero products | Avoid storing zeros | Coordinate contraction implemented locally |
| Pareto execution planning | Optimal feasible operation count | Controlled peak live entries | Within bounded planning model when search completes |
| ETG | Potentially cheaper information routing | Potentially less data movement | Restricted planar cost implemented; general theory research |
| ATG | Potentially cheaper arithmetic representations | Potential representation compression | General framework research |
| Modular arithmetic | Parallel exact computation | Bounded modular coefficients | Primitives exist; end-to-end advantages unproven |
| Rational reconstruction | Recover exact results after modular computation | Potentially smaller intermediates | Bounded reconstruction implemented locally |
| Adaptive representation selection | Select cheaper algorithms | Select cheaper storage formats | Planned |
| Custom compiler | Eliminate redundant computation | Optimise memory layouts | Planned |
| Specialised hardware | Accelerate selected operations | Reduce memory traffic | Planned |

## 6. Qualitative research potential (not measured)

Very high: high-dimensional tensor computation, memory-efficient scientific computing, mathematical compiler optimisation, sparse neural-network computation.

High: classical quantum circuit simulation, LLM inference optimisation, exact symbolic mathematics, distributed computing, energy-efficient processor design.

Speculative: general-purpose quantum speedup on classical hardware. No such advantage has been established.

## 7. Proposed differentiating architecture

Original computational problem -> candidate representations (dense, sparse, tensor network, modular, geometric, exact rational) -> adaptive representation discovery -> joint optimisation (computation, memory, communication, precision, energy) -> mathematical equivalence verification -> native execution (CPU, GPU, FPGA, eventually custom processor).

Many individual techniques already exist. The research question is whether certified automatic selection and transformation across mathematical domains can deliver better end-to-end outcomes than strong existing optimisers. ETG/ATG theoretical quantities are not automatically physical memory or latency metrics. Do not equate classical simulation with physical quantum computation.

## 8. Competitive benchmark programme

| Category | Baselines |
|---|---|
| Dense | NumPy, OpenBLAS, Eigen |
| Sparse | SciPy, SuiteSparse |
| Tensor contraction | opt_einsum, cuTensorNet |
| Exact mathematics | GMP, FLINT |
| Compiler | LLVM, MLIR, XLA, TVM |
| Neural networks | PyTorch, JAX |
| Quantum simulation | Qiskit Aer, quimb |

Measure wall-clock latency and throughput, peak resident memory and allocator bytes, memory bandwidth and data transfers, energy per workload, operation counts, accuracy/exactness, compilation/planning/representation-conversion overhead, cold and warm execution. Record toolchain and library versions, hardware, threads, precision, seed, workload parameters and resource limits. Compare equivalent mathematical semantics and include failed/infeasible cases; separate kernel-only and end-to-end results. Use repeated trials and report distributions and uncertainty. Compare tuned baselines and avoid comparing arbitrary-precision exact arithmetic against floating point as if they were equivalent.

Required ablations: baseline; standard optimisations; +ETG; +ATG; +both; +adaptive representation search; +specialised hardware when available. Include dense and sparse crossover, adversarial fill-in, coefficient growth, highly entangled circuit cases and planning-budget exhaustion. Preserve frozen unseen workloads and negative controls. Publish reproducible scripts, raw measurements and exact revision identifiers. Establish competitive improvement before recommending hardware investment.

## 9. Deferred implementation and acceptance gates

- [ ] Import and verify the full native foundation on GitHub; resolve known in-scope implementation limitations before stage promotion.
- [ ] Implement byte-level resource accounting and safe native interfaces.
- [ ] Establish native performance and peak-memory baselines before adding research optimisers.
- [ ] Benchmark sparse/dense format crossover and automatic representation selection.
- [ ] Benchmark joint arithmetic/memory planning against strong contraction planners, including search overhead.
- [ ] Evaluate bounded modular arithmetic and rational reconstruction against direct exact arithmetic.
- [ ] Specify and validate theorem-level ETG/ATG/adelic semantics; isolate their incremental contribution.
- [ ] Implement adaptive arithmetic/representation selection with equivalence certificates and bounded search.
- [ ] Calibrate geometric costs against measured memory traffic, latency and energy.
- [ ] Benchmark compiler optimisations; only then justify custom ISA, assembler and FPGA work.
- [ ] Validate integrations with SCIENTIA-X, APEDP, neural networks and quantum simulation on independent workloads.
- [ ] Report competitive results, limitations, negative results and reproducibility evidence before any superiority claim.

External blockers (e.g. unavailable hardware or external mathematical review) are tracked separately from implementation deficiencies. GitHub access is restored; source import and remote CI verification remain pending at recording. This roadmap is deferred until the user returns to the performance research; no new feature implementation is authorised by this documentation change.

## 10. Long-term objectives

Computational reduction (eliminate unnecessary operations); memory reduction (compact mathematical representations); communication reduction (less data movement); energy reduction (less work and traffic); adaptive computation (select appropriate arithmetic domains and algorithms); hardware acceleration (compile optimised mathematics into efficient native instructions); mathematical correctness (verify transformations and preserve semantics).

Instead of requiring increasingly powerful hardware to solve expensive mathematical problems, investigate how to make the mathematics itself less expensive to compute. Keep AXIOM-GTC independently versioned and reusable. The benefits to SCIENTIA-X, APEDP, neural networks, LLMs, scientific applications and computational hardware are hypotheses to validate, not guaranteed improvements.

## Active research extension, 2026-12-15
[R01–R10](STRASSEN_ATG_DISCOVERY.md) implements a bounded research agenda for Strassen-spectrum witnesses, ETG/ATG and adelic comparison, absolute-shtuka source study, Lean semantic bridges and cost-aware proof-producing search. The initial bilinear probe reduces symbolic multiplication counts but adds additions; no measured latency claim. G0 unchanged. Reusable workspace and native performance backlog retained.
