# AXIOM-GTC — Limitations and external blockers

Status: 2026-12-15. Based on dev12 local validation: 108 tests passed; dev11 exact-head remote CI passed; dev12 exact-head CI pending; no stage promotion. The complete dev7 archive has been imported (43 files, matching Git blob hashes; source commit `e892e1c`). No new tests executed for this documentation change.

## Native engineering limitations (open)

- N01 — Byte-level live-memory and GMP allocation accounting. Logical caps on tensor rank, entries, scalar work and coefficient size, and native chain live-entry accounting are not physical byte or RSS limits. Python objects, GMP limbs/scratch, ABI copies, coordinate indices, maps and allocator overhead remain unaccounted. Input matrices remain resident; no general graph scheduling, fusion or interleaved evaluation. Dev8 adds a configurable native serialized-output content byte cap (1..64 MiB), checked during multi-entry serialization and before final publication; allocator capacity, GMP scratch, individual conversions and total process memory remain unaccounted.
- N02 — Rust core and versioned ABI consumer/interoperability are not implemented. Existing C++17/GMP ABI 10 kernels are native, Python is independent reference and interface; no Rust/MLIR/ISA/hardware performance claim.
- N03 — Decimal transport and allocation overhead. Hexadecimal interval endpoints avoid Python digit-conversion limits, but zero-copy and batched interfaces, automatic backend selection and native wheel packaging are absent. Dev8 distinguishes serialized output exhaustion with ABI status 4; the Python wrapper restores per-thread limits and the worker applies its transfer cap conservatively to native output.
- N04 — Stronger isolation. C ABI requires trusted readable raw pointers and shared library. GMP allocation failure can terminate in-process callers. Optional Linux worker limits CPU, address space, output file size, wall time and transfers; validates output shapes; rejects malformed requests. Trusted harness verifies CPU termination and oversized allocation rejection, not all kernel exhaustion. Parent memory, filesystem/network access and child descendants are not sandboxed. No hostile-input security claim.
- N05 — Comprehensive fuzzing, concurrency and stress tests. Standalone ASan/UBSan smoke tests cover native operation families, not the entire differential suite. Initial eight-thread stress covers contraction, CRT and rank. Reduced-threshold native search exhaustion and recovery now tested in dev11; full-ceiling stress and broader fuzzing remain open.
- N06 — Native package distribution, portable builds and supply-chain review. Local CI uses pinned actions, but dev11 exact-head remote CI succeeded; dev12 exact-head CI remains unverified. Only tested Linux/GCC scope claimed.
- N07 — Hardware-calibrated data movement and geometry costs. Theoretical information cost and logical entries are not physical latency, energy or RAM.
- N08 — Competitive performance benchmarks. Local dev12 report records 108 passing tests; correctness in tested scope is not speed or memory superiority.

## Mathematical limitations (open)

- M01 — Automatic sparse/dense representation selection and optimised compressed/block layouts. Coordinate sparse contraction counts matching products and bounds transient nonzero output entries, not index-building work, physical bytes or serialization. Accumulation order can affect coefficient-limit rejection; accepted results are exact.
- M02 — Scalable Smith normal form and coefficient-growth mitigation. Bounded full integer SNF returns D,U,V for matrices up to 32×32. Tests check D=U*A*V, determinants ±1 and canonical diagonal; kernel does not independently multiply the certificate or run formal proof checking on every return. Work counts scan/update units rather than bit complexity; 4096-bit stored coefficient and quotient limits do not bound every GMP scratch value. Feasible inputs may be rejected by caps. No scalable/modular SNF algorithm.
- M03 — General precision-propagating p-adic field semantics including negative valuations. Dev6 integral ring Z/p^N Z supports reduction, addition, subtraction, multiplication and unit inversion/division at fixed absolute precision; prime <=2^31−1, precision 1..4095, modulus <=4096 bits. No implicit precision adjustment or general Q_p arithmetic in dev6. Local dev7 ABI v6 bounded field balls now support negative valuations and precision propagation; all 84 local tests pass. Exponents ±4095, unit modulus <=4096 bits. Correlated uncertainty, automatic refinement, unrestricted precision and general number fields remain open. Ring residues are not exact rationals without certificates.
- M04 — Higher-dimensional certified mean width. Planar shared-index cost has exact convex-hull predicates, integer-square-root grid bounds and rational logarithm with explicit tail. Float wrapper rejects excessive interval widths; precision is bounded and absolute, not universal relative accuracy.
- M05 — General Euclidean tensor spectrum evaluation. Current planar model is deliberately narrow; no general ETG theorem is claimed.
- M06 — General arithmetic tensor geometry, number fields and valuation-aware tensor families. Finite-field rank and bounded SNF/CRT/reconstruction are foundations, not a complete ATG implementation.
- M07 — Adelic comparison engine for proven or explicitly conditional tensor families.
- M08 — Theorem-level specification and verification. Original manuscripts not yet mapped proposition-by-proposition to verified definitions, assumptions, proofs and implementation. Unproved hypotheses must remain conditional.
- M09 — Adaptive arithmetic-domain selection and bound inference. CRT reconstructs uniquely within supplied inclusive bounds; rational reconstruction checks reduced candidates under 2*A*B < m, congruence and coprimality. Automatic bound inference, domain switching and reconstruction beyond certified scope remain absent.

## Planner-specific boundaries

- Exact optimality only within resident-input, whole-matrix, depth-first binary schedule model. Legacy work mode selects a tree by old split tie-break and minimises peak for that tree; peak mode minimises logical live entries, not work among all peak-optimal schedules. Default joint Pareto mode minimises work under a live-entry cap, then peak, when search completes. Deterministic limits: 2,000,000 candidate pairs, 100,000 retained states, 100,000 temporary peak keys per planning cell. Search exhaustion is not infeasibility. Dev11 adds configurable native thresholds within these hard ceilings; reduced-limit native rejection, recovery and worker propagation tested. Full-ceiling stress remains open.
- Native execution checks logical entry transitions; not live byte-level accounting. No fused multiplication, arbitrary graph scheduling, input release/reuse, or measured hardware advantage.

## External blockers / dependencies — not implementation limitations

- GitHub repository creation/access: RESOLVED. Private psalmprax/axiom-gtc and master/stage/feature/reference-foundation exist; documentation and native source commits verified. Exact-head CI verification is still open, not an access blocker.
- Rust toolchain unavailable in previously used local environment (recheck when implementing); missing Rust implementation remains a limitation.
- FPGA equipment/silicon resources unavailable locally; hardware gates remain future work.
- Independent external mathematical/scientific review outstanding; external dependency.
- Authenticated local gh CLI previously unavailable; connected GitHub integration works.

## Promotion rule

Remain at reference-foundation repair; no compiler/ISA/hardware promotion until in-scope limitations have been addressed with evidence. Future research objectives are tracked in TODO.md, and performance work is deferred in docs/PERFORMANCE_RESEARCH_ROADMAP.md. Do not equate missing external resources with resolved software defects or claim zero limitations based solely on passing tests.

See [dev7 local validation](docs/DEV7_LOCAL_VALIDATION.md). The replacement import script was verified against a temporary local bare repository. Direct Git access from this environment still fails DNS resolution for github.com; the GitHub connector successfully imported all 43 files without changing their bytes. The feature branch contains the native source; remote CI verification and promotion remain outstanding.

See [dev8 validation](docs/DEV8_VALIDATION.md) for precise byte-budget boundaries. Native source and tests committed atomically, 88 local tests passing; no promotion and no benchmark claim.

Dev9 adds a per-call Python-side aggregate encoded bulk coefficient byte budget (including NUL), but scalar parameters, pointer/index arrays, Python allocation overhead and GMP memory are excluded; direct C ABI input accounting is still missing. See [dev9 validation](docs/DEV9_VALIDATION.md). No total-memory or performance claim.

Dev10 supersedes the dev9 native-input gap: parsed scalar and bulk coefficient strings now share a per-operation C++ input byte budget (including NUL), also available to direct C ABI callers. Caller allocations, shape/index/pointer metadata, vector capacity, GMP scratch and total RSS remain outside this accounting; no total-memory or performance claim. See [dev10 validation](docs/DEV10_VALIDATION.md).

Dev11 candidate and state limits are logical counts (including initial leaves), not a physical allocation bound. See [dev11 validation](docs/DEV11_VALIDATION.md) for precise limitations and evidence; no stage promotion.

## Dev12 coordinated audit (current; supersedes historical statements of absence)

See [all 17 limitation categories and acceptance criteria](docs/FOUNDATION_LIMITATION_AUDIT.md), [implementation evidence](docs/DEV12_VALIDATION.md), and [mathematical scope](docs/MATHEMATICAL_SCOPE.md). Native ABI 10 implements borrowed binary batched i64 input and coarse native mean-width bounds; the bounded adaptive representation/domain APIs, Smith verification and exact-source refinement are implemented; Rust consumer/checked kernel source exists but has not been compiled locally. Worker timeout group handling and native install improved. Pilot shows sparse runtime potential and dense planning overhead, not memory reduction or competitive superiority. All broader limitations remain open as specified in the audit. No stage promotion.
