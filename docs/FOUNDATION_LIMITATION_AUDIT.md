# All-limitations audit — dev12

Recorded 2026-12-15. Status definitions: "partial" means concrete work in this batch, not closure; "research open" means missing mathematical/algorithmic capability; "external validation" is a dependency, not a software fix. All 17 categories remain tracked, including overlap with future gates. No silent reclassification of defects as blockers.

| ID | Coordinated repair / evidence | Still open / acceptance criteria |
|---|---|---|
| N01 | Binary input byte budget; existing native text budgets and process limits; pilot peak RSS | Full allocator/GMP limb and scratch accounting, intermediate memory, separate parent accounting, native memory-exhaustion tests. Do not install process-global GMP allocator hooks in a shared library. A dedicated worker executable can own allocator hooks before GMP use. |
| N02 | Rust checked integer kernel, safe C ABI consumer, lockfile, pinned CI | Compile/test Rust job; expand independent Rust tensor/arbitrary-precision engine and differential tests. |
| N03 | Aligned borrowed i64 buffers, exact batched native dots, no decimal input | General tensor/rational binary format, owned output buffers, broader batch API, concurrency/lifetime proof. |
| N04 | Minimal worker environment, separate session, timeout group kill; existing OS caps | Hostile-code sandbox not claimed; normal-exit and escaped descendants, filesystem/network constraints, parent memory and allocator failure. |
| N05 | 108 local tests, native sanitizer smoke including new kernels, 120 adaptive cases, geometry and binary rejection, 50-seed full-chain stress sweep | Full-default-ceiling witness, broader fuzz and sanitizer differential runs, native exhaustion stress. |
| N06 | CMake installation of library/header verified; pinned Rust build/test job | Native wheels, portable builds, dependency/license/SBOM review, remote exact-head matrix. |
| N07 | First reproducible exact-semantic latency/RSS pilot | Hardware-calibrated data movement, bandwidth/energy/allocator instrumentation and model fit. |
| N08 | 36 measured samples and exact digest agreement; raw CSV and script | Strong exact competitor baselines, representative size/density/crossover, rigorous repeat/uncertainty and end-to-end comparison. |
| M01 | Automatic bounded dense/sparse plan and execution | Compressed/block layouts, fill-in-aware memory and conversion costs, planning overhead and general DAG. |
| M02 | Independent Smith certificate verification with fail-closed bounds | Scalable/modular SNF and coefficient-growth mitigation, broader verification budgets. |
| M03 | Refine exact-source p-adic ball with consistency check | Correlated uncertainty, automatic refinement policies and broader domains. |
| M04 | Native exact-rational coarse mean-width bounds, 1..16 dimensions | Arbitrarily tight certified higher-dimensional integration and normalized shared-index price. |
| M05 | Source-level scope and raw-width versus normalized-price distinction documented | General Euclidean tensor spectrum evaluation, explicit spectral points, theorem hypotheses. |
| M06 | Bounded modular-domain dot selection and valuation/refinement primitives; source scope recorded | General ATG, two-error theorem semantics, number fields, approximation/wire-cost certificates. |
| M07 | Complete-prime-support scalar rational product formula verifier | Adelic tensor comparison over number fields/completions, theorem assumptions and certificates. |
| M08 | Explicit elementary proof obligations and independent certificate checks | Proposition-level specification, formal verification and independent scientific review. |
| M09 | Inferred signed reconstruction bound, direct/modular selection and resource-aware fallback for integer dot | General rational/tensor-domain selection, measured cost calibration, bound inference and equivalence certificates. |

## Blockers/dependencies, separate from above
GitHub access/source transfer resolved; remote exact-head CI is validation work. Local Rust compiler absent; hosted CI configured but must be checked. FPGA and independent scientific review remain external dependencies. License and public distribution decision not made. Do not claim zero limitations. No compiler/assembler/FPGA promotion.

## Consolidated next repair batch
1. Resource accounting architecture: dedicated native worker, allocator telemetry and safe binary buffers; actual kernel allocation-exhaustion/timeout tests.
2. Mathematical scope and independent proof/certificate suite: refined geometry, arithmetic/adelic source mapping, scalable SNF and correlated precision.
3. Measured execution and packaging: reduce dense planning overhead, compare strong exact baselines, Rust CI/interoperability and native wheel/platform validation.
Retain existing TODO and performance research roadmap.
