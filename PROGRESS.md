# Progress — hardened local reference candidate (0.1.0.dev1)

Previous: 15 unittest methods; this candidate: 29 methods, all passing on Python 3.13.5. No remote CI or publication.

Implemented: dense immutable typed exact tensors with arbitrary paired axes; scalar and outer contraction; per-matrix/tensor entry limits, coefficient bit limits and scalar-work rejection; bounded input iteration; per-intermediate entry-constrained matrix-chain dynamic programming; CRT unique bounded recovery; rational planar cost enclosures; finite-field rank; small Smith invariant factors; full commit pins for CI actions.

New checks: 729 constrained chain cases against brute force; 121 signed CRT recovery cases; 15 high-precision decimal geometry comparisons; 27 tensor/matrix cases and multi-axis independent sums; 1,024 finite-field rank fixtures; 625 exhaustive 2x2 Smith fixtures; 100 seeded unimodular row transformations. Existing 243 unconstrained planning, 50 chain execution and 105 CRT cases retained. These case counts overlap test methods and are not separate test counts.

No new scientific theorem, measured speedup or hardware claim. No general ATG or adelic implementation. No promotion to compiler stage.

Additional independent local differential check: 250 seeded random integer matrices (dimensions 1–5) against SymPy `smith_normal_form(..., domain=ZZ)`: 250/250 passed. SymPy is an optional validation oracle, not a runtime dependency. Python bytecode compilation, demonstration and shell syntax checks also passed. CI pins corroborated against published workflows (https://chromium.googlesource.com/external/github.com/pyca/cryptography/+/e1ef668dbaaa3e7ed37b0e4fa7bcba38c9d8fea1/.github/workflows/ci.yml); upstream security review is separate.

## 0.1.0.dev2 — native foundation repair

Added C++17/GMP exact dense contraction (including scalar, outer and multi-axis operations) and matrix multiplication through a versioned C ABI and explicit ctypes interface. C++ runs independently of Python. The original 29 reference methods plus four native methods passed (33/33), including 300 seeded tensor contractions and 64 matrix cases compared with the Python oracle. Release and ASan/UBSan standalone CTest passed. CI and the publication script now require native verification. No Rust port, native geometry or compiler promotion. GitHub lookup remains 404. No measured speedup. See LIMITATIONS for open engineering work.


## 0.1.0.dev3 — complete native reference-kernel parity and partial containment

- Added C++ implementations of chain planning, p-adic valuations/norms, CRT and bounded integer recovery, finite-field rank, bounded Smith invariant factors and certified planar cost intervals. ABI v2 requires rebuilding previous libraries. Native chain execution uses Python orchestration, not Python mathematical kernels. Large certified interval endpoints use hexadecimal serialization.
- Added deterministic differential comparisons: 974 chain plans (including 729 constrained cases, 243 unconstrained and 2 maximal-length chains), 50 executed chains, 595 p-adic norm fixtures plus nonzero valuations, 225 CRT and 121 signed CRT recovery cases, 1,124 finite-field rank fixtures, 775 Smith invariant cases and 160 geometric interval fixtures; extra boundary and negative cases. These are comparison cases, not additional test methods. Added 256 concurrent tasks across eight threads, exercising contraction, CRT and rank.
- Added optional Linux process containment for contraction/matmul. Initial test exposed host Python site startup overhead exceeding the worker address-space cap; fixed by using `-I -S` and a trusted explicit package path. Tests cover success, invalid input, logical rejection, wall timeout and both transfer directions. CPU/AS exhaustion and other kernels remain unverified/uncontained, and this is not a hostile-input sandbox.
- Local verification: 43 unittest methods passed (29 reference, 14 native), including prior 300 tensor and 64 matrix comparisons. Release CTest and standalone ASan/UBSan CTest pass. Python 3.13.5, GCC 14.2.0, Linux. No remote CI, Rust build, formal theorem proof, competitive speedup, or compiler/hardware promotion. GitHub lookup again returned 404.

## 0.1.0.dev4 — native chain execution and complete worker coverage

- ABI v3 adds `gtc_chain_live_plan` and `gtc_chain_execute`. All original operands remain resident; the logical peak model counts temporary matrix entries and allocation/release order. The new planner selects minimum arithmetic work (legacy split tie-break) or minimum peak entries over recursively evaluated binary schedules, and rejects caps that its selected plan cannot meet. Native chain evaluation independently counts logical live entries and checks the predicted peak. One native call replaces Python per-node orchestration. This does not account for bytes, GMP limb allocations, scratch, ABI transfer or allocator overhead, and does not solve joint work-under-memory-cap optimization.
- Added independent enumeration of 40 evaluation schedules for each of 243 dimension combinations (9,720 schedule evaluations), 486 native/reference plan comparisons before cap variants, and 200 exact native/reference execution comparisons across 100 seeded chains and two objectives, including caps, coefficient overflow, one-matrix chains, right-first scheduling and no Python matmul fallback. Historical legacy split-choice witness: dimensions (1,1,1,2,2), selected work plan 7 multiplications/13 live entries, selected peak plan 8/12. **Correction in dev5:** these are not a genuine Pareto trade-off; a 7/12 plan exists.
- Extended optional Linux subprocess containment to all existing native operation families using an allowlisted, bounded plain-value JSON protocol with hexadecimal rational encoding. Tests cover 13 additional successful worker calls plus generator normalization, logical rejection, output limits, timeout and arithmetic failures. A separate trusted harness using the same limit setter verified that a 256 MiB allocation under a 64 MiB AS cap fails and a CPU-consuming subprocess under a one-second CPU cap is terminated. No claim of hostile-input security or per-kernel exhaustion coverage.
- Local verification: 51 unittest methods passed (including 8 added methods); release and standalone ASan/UBSan CTest pass. See `docs/validation-dev4.txt`. ABI v1/v2 binaries must be rebuilt. No Rust build, remote CI, hardware implementation, measured competitive speedup, or general ETG/ATG theorem claim. Remain in the current foundation until open implementation limitations are addressed. GitHub lookup in this development session returned 404.


## 0.1.0.dev5 — joint native planning and rational reconstruction

- ABI v4 adds the joint Pareto planner and rational reconstruction. Default live-chain planning/execution now use joint optimisation; explicit legacy work/peak and `execute_chain` semantics remain available. The planner minimises work under a logical live-entry cap, then peak, with a deterministic candidate/state search limit and a distinct search-limit exception. Execution still checks arithmetic work and actual logical live entries. Exactness is restricted to the resident-input, whole-matrix, depth-first binary schedule model; search exhaustion is not infeasibility. No claim about physical memory or speed.
- Corrected the dev4 trade-off interpretation: dimensions (1,1,1,2,2) admit 7 multiplications/12 live entries. A genuine trade-off is (1,1,1,3,2): 10/15 under cap 15, and 9/16 under cap 16. Exhaustively compared 9,720 small schedules across 243 dimension combinations and all 829 distinct cap cases; added 50 seeded six-matrix cases (67,200 schedule evaluations), native/reference result comparisons, budget rejection and isolated-worker calls. These cases are contained in test methods.
- Added reduced rational reconstruction using extended Euclid with explicit input bounds and uniqueness/congruence/gcd checks, through native ABI and both Python interfaces. Exhaustively checked 8,558 residue/bound/modulus cases per backend against independent brute-force enumeration; also tested a 4,095-bit modulus, CRT composition and worker execution. No automatic bound inference or general ATG/adelic theory.
- Verified local release build, 62 unittest methods and standalone native tests. Fresh extracted archive verification includes sanitizer CTest and is recorded in `docs/validation-dev5.txt`. GitHub connector lookup returned 404 again; no publication, remote CI or Rust toolchain. Remaining native memory, security, Rust, fuzzing, distribution, benchmark and mathematical fidelity limitations prevent stage promotion.


## 0.1.0.dev6 — native Smith certificates, integral p-adic ring and sparse contraction

- Native ABI v5: full bounded Smith form (D,U,V) with elementary unimodular transformations; independent test verification of D=U*A*V, det(U),det(V)=±1 and canonical diagonal. 625 exhaustive 2×2 fixtures and 300 seeded rectangular fixtures agree with the existing minor oracle. Additional larger/rank-deficient fixtures up to 32×32, negative/zero/large-coefficient cases, work/bit limit rejection and isolated-worker tests passed.
- Fixed absolute-precision integral p-adic ring Z/p^N Z (reduce/add/subtract/multiply/unit inverse/unit division) in C++ and independent Python reference. 7,434 exhaustive operation checks per backend (including expected rejection of nonunits), plus rational reduction, precision consistency, 4096-bit modulus and worker checks. No general Q_p field implementation.
- Canonical sparse exact tensor contraction in C++ and Python, with transient nonzero accumulator caps and matching-product budgets. 300 seeded dense-oracle comparisons per backend and additional scalar, cancellation, invalid coordinates, multi-axis, work/entry/bit-limit and isolated-worker cases. Tested input logical size 10^15 and output logical size 10^20 with two stored entries. No measured memory or performance advantage.
- Release compilation, standalone CTest, all 78 Python/native unittest methods and standalone ASan/UBSan CTest passed locally. This is 16 additional methods over dev5; counts above are cases within methods. One initial p-adic fixture incorrectly expected 15 for 7/5 modulo 16; the correct residue is 11 (5*11 ≡ 7 mod 16). Corrected fixture and reran tests.
- GitHub repository lookup still 404; no remote CI or publication. Rust unavailable locally. No new research-stage promotion. Byte-level memory, stronger isolation, Rust interop, benchmarks, broader ETG/ATG/adelic mathematics and formal verification remain open.

## 0.1.0.dev7 — bounded p-adic field balls

- Native ABI v6 and independent Python reference support signed valuation/absolute precision, canonical zero-containing balls, addition/subtraction/multiplication, inversion and division, including precision propagation and explicit nonzero-divisor checks. Independent uncertainty semantics; not correlated or arbitrary precision arithmetic.
- Local release CTest, all 84 Python/native unittest methods and standalone ASan/UBSan CTest pass. Six new test methods include 360 seeded exact-rational ball pairs per backend (five operation families), 500 native/reference pairs, boundary and worker checks. No new external mathematical review or performance measurement.
- Repaired stale publication configuration: existing master/stage branch structure, not repository creation. Full remote source import and remote CI remain outstanding. No promotion to compiler/ISA/hardware stages.

## 0.1.0.dev8 — serialized native output limits

- ABI v7: configurable thread-local output content byte cap; checked incremental serialization and final publication, distinct status 4, no partial result. Python NativeEngine exposes max_output_bytes and NativeOutputLimit, restores thread-local settings, and isolated worker applies its transfer cap.
- 88/88 local unittest methods, release CTest and standalone ASan/UBSan CTest passed; four new regression methods including 128 mixed-limit concurrent calls. All eight source/test blobs matched locally tested files before atomic publication in f68075c.
- Dev7 CI succeeded on 67eebbbc (run 49421418720); dev8 exact-head CI pending at recording. No new performance or total-memory claim. Remaining implementation limitations keep promotion gate closed. See docs/DEV8_VALIDATION.md.

## 0.1.0.dev9 — aggregate bulk input limits

- Python C ABI binding now incrementally encodes bulk coefficient arrays under one per-call byte cap; no star-expanded encoded array arguments. Worker passes its transfer cap into the bulk encoder. ABI v7 unchanged.
- 92/92 local unittest methods, release CTest and standalone ASan/UBSan CTest passed; four new methods, including 128 mixed-limit concurrent calls. Five source/test/package blob hashes matched local files (e157219).
- Dev8 exact-head remote CI passed (49422195693); dev9 exact-head CI pending. Total memory accounting, scalar parameters and direct C ABI input bounds remain open. No promotion or competitive benchmark claim. See docs/DEV9_VALIDATION.md.

## 0.1.0.dev10 — native coefficient input limits

- ABI v8 adds thread-local per-operation input-byte accounting in both native coefficient parsers, including scalar and bulk strings, status 5, and scoped reset. Python applies/restores its configured limit for all native computational calls; worker integration inherited.
- 96/96 local unittest methods, release and standalone ASan/UBSan CTest passed; four new methods including 128 mixed-budget concurrent calls. Six source/test/package blob hashes matched local files (4c5090b).
- Dev9 exact-head CI passed (49423994958). Dev10 exact-head CI pending at recording. Full allocation accounting remains open; no new research-stage promotion or performance claim. See docs/DEV10_VALIDATION.md.

## 0.1.0.dev11 — native planner exhaustion controls

- ABI v9: configurable per-thread joint candidate/state budgets within existing hard ceilings; initial leaf states checked, status 3 preserved. Python and worker expose settings and restore or isolate them. No change to legacy work/peak modes.
- 101/101 local unittest methods, release CTest and standalone ASan/UBSan CTest passed; five new methods, including 128 mixed-budget concurrent calls. Seven source/test/package blobs match local files (8b625bc).
- Dev10 exact-head CI passed (49425183985). Dev11 exact-head CI pending at recording. Full-default-ceiling stress, allocator accounting and mathematical limitations remain open; no new performance claim or promotion. See docs/DEV11_VALIDATION.md.

## 0.1.0.dev12 — coordinated engineering and mathematical repair

- Dev11 exact-head remote CI passed (49426122766). ABI 10 native zero-copy input i64 dot batches and mean directional width bounds, adaptive representation/domain selection, Smith certificate verification, exact-source p-adic refinement, scalar rational product formula check; CMake install and worker timeout group/environment hardening; initial Rust kernel and C ABI consumer, pinned CI (unverified locally).
- 108/108 local unittest methods, release CTest and standalone ASan/UBSan CTest passed; 120 adaptive cases and 16-dimensional geometry tests; 50-seed full-chain stress sweep found no full-default-ceiling witness. 36 fresh-process exact-result-matched benchmark samples, no physical-memory reduction established; dense planning overhead remains. All changed source/test/build/benchmark blob hashes matched local records. Dev12 remote CI pending.
- All 17 limitation categories audited simultaneously; no premature closure. See docs/DEV12_VALIDATION.md, docs/FOUNDATION_LIMITATION_AUDIT.md and docs/MATHEMATICAL_SCOPE.md. No stage promotion.
