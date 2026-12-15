# Dev12 — coordinated foundation repair and evidence

Date: 2026-12-15. Native ABI 10. This batch audits all 17 registered limitation categories and advances multiple engineering and mathematical workstreams together. It does not declare every limitation resolved. No promotion.

## Verified baseline and implementation

Dev11 exact-head 3ef1a5c8e64da78bd757bd1a00a24e212ff3cd45 passed remote CI (run 49426122766).

Local dev12 bash verify-local.sh completed successfully: GCC 14.2.0, Python 3.13.5, 108/108 unittest methods (101 previous + seven new methods), release standalone CTest 1/1 and standalone ASan/UBSan CTest 1/1. Native library/header CMake installation passed. All 17 source/test/build/benchmark-script files and the raw 36-sample CSV have Git blob hashes checked against the local files before publication. Rust compiler unavailable locally; pinned Rust 1.85.1 CI job added and must pass before Rust interoperability is verified.

Implemented:
- Native signed int64 batched dot products use borrowed aligned contiguous buffers, no decimal input encoding, GMP exact accumulation (including sums beyond signed i128), existing byte/work/output caps and no partial result on rejection. Python accepts writable native-endian format q buffers only; caller must not mutate/resize while native code executes. Read-only, differently typed, strided and unaligned buffers rejected. Output is still serialized. Direct ABI requires trusted readable arrays.
- CMake install rules for library/header; build/test script verifies install. No native wheels or cross-platform distribution claimed.
- Linux worker starts a separate session with a minimal environment, kills its process group on timeout, and retains resource caps. This is not a security sandbox: normal-exit descendants, escaped process groups, filesystem and network access, parent allocations and trusted library behavior remain outside guarantees.
- Dependency-free Rust crate: safe valuation and borrowed-buffer native dot consumer, exact decimal result owned/freed by library, independent checked i64/i128 dot rejects overflow. Rust CI required; not a full Rust arbitrary-precision engine.
- Adaptive dense/sparse selection based on exact counts of matching scalar products, conservative logical caps; canonical sparse output. No automatic retry after resource rejection. Index building, conversion and transient fill-in may dominate and are not represented by product counts.
- Public independent bounded Smith certificate verifier (D=UAV, determinant ±1, nonnegative divisible diagonal), not a new scalable SNF algorithm.
- Exact-source p-adic refinement rejects inconsistent prior balls; no digit fabrication, no correlated-uncertainty engine.
- Native and independent reference coarse mean directional width bounds in dimensions 1..16, up to 4096 sites. Raw uniform-sphere directional mean width, NOT segment-normalized spectral price. See mathematical scope note.
- Scalar rational product formula with caller-supplied complete prime support; rejects incomplete support. Not the adelic tensor comparison theorem.
- Bounded integer dot domain selection: infer B=n*max|a|*max|b|, use coprime prime-power moduli with product >2B, compute residue dot products via native contraction, recover via native signed CRT. Auto uses an explicitly heuristic bit-size threshold and falls back to feasible direct plan before computation if modular budget insufficient. Python orchestrates conversion and planning; no general domain optimizer or modular speedup proven.
- Seeded adaptive contraction differential cases (120), 16-dimensional geometry comparisons, malformed/unaligned buffer rejection, extreme integer result, corrupted Smith certificate and inconsistent refinement rejection; prior regression suite retained. Full-length planner stress sweep over 50 seeds of 128 matrices with dimensions 1..32 found no default-ceiling exhaustion witness; does not establish worst-case safety.

## Pilot exact-integer performance baseline

Script: benchmarks/foundation_baseline.py. Raw data: docs/validation-dev12-benchmark.csv.
Command used: PYTHONPATH=src python -S benchmarks/foundation_baseline.py /path/to/libaxiom_gtc_native.so --size 24 --repeats 3

36 fresh-process samples: 24x24 seeded exact integer matrix multiplication; requested input densities 100%, 10%, 1%; four execution methods; three trials per case. Exact dense result SHA-256 agrees across all methods within each density. Linux x86_64, Intel Xeon Platinum 8573C (5 visible CPUs), Python 3.13.5, GCC 14.2.0; native single-threaded kernel. Python -S disables ambient site startup. Timer includes planning/conversion and result construction, excludes process startup, prebuilt inputs and native library initialization. RSS is whole-process peak high-water mark including interpreter and libraries; not allocated bytes. Pilot built before final binary-dot alignment hardening; benchmarked contraction paths unchanged by that hardening. Initial larger/ambient-site benchmark attempts timed out and were not used. SymPy optional comparator was not included in the completed pilot. No independent hardware, energy, or competitive-library claim.

| Density | Python reference ms | Native dense ms | Native sparse ms | Adaptive ms |
|---|---:|---:|---:|---:|
| 100% | 26.170 | 4.967 | 21.944 | 10.996 |
| 10% | 26.820 | 3.646 | 1.453 | 1.611 |
| 1% | 25.918 | 2.940 | 0.460 | 0.642 |

Adaptive is ~2.21x slower than native dense on the dense fixture, ~2.26x faster on the 10% fixture and ~4.58x faster on the 1% fixture. These are limited pilot median ratios, not general speedup. Maximum observed process peak RSS across cases 17144–17780 KiB; no demonstrated physical-memory saving from these small fixtures. Native sparse direct is faster than adaptive in both sparse cases, exposing planning overhead. Do not equate arithmetic work reductions with real time, or geometry with physical traffic. Larger workloads, strong exact baselines, repeated randomized trials, allocator and bandwidth metrics, confidence intervals, and energy measurements remain open.

## Promotion

All 17 categories audited in FOUNDATION_LIMITATION_AUDIT.md. Dev12 local tests passed; remote exact-head Python and Rust jobs are separate evidence and not yet verified. Preserve one feature branch, no stage/master update. No compiler/ISA/hardware promotion. Deferred performance roadmap retained.
