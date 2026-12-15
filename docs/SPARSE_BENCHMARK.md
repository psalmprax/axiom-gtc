# Frozen sparse matrix multiplication comparison

Scope: exact signed small integer sparse matmul, not general rational or arbitrary-precision performance. Frozen script: [benchmarks/sparse_frozen.py](../benchmarks/sparse_frozen.py). Raw data: [sparse-frozen.csv](sparse-frozen.csv). Baseline native source blob 808b7bddc78bf679d82335300460476448d60396 (dev12 812b695b44f5a56e9e83a595bccb9901f60e7b3c); after source blob 506f19f506125ceb2b7c7d2ad8f2f086f89f8aba (65b3f97). Script Git blob 75eb8f99ced369fdf6f28e96d59e40d8220bd071. Source and script hashes checked before commit.

Linux x86_64, Intel Xeon Platinum 8573C, five visible CPUs, Python 3.13.5, GCC 14.2.0, SciPy 1.17.0, NumPy 2.3.5. Seed 817203; four fixed shapes/densities, three repetitions per method per fixture, alternating order. Fresh process per sample. Single-thread environment limits. Timer excludes imports, engine initialization and raw coordinate fixture creation; includes constructing each library's representation, multiplication and canonical sparse output. Peak RSS is whole-process high-water mark including interpreter and libraries, not kernel allocations. Small sample sizes and ambient noise preclude statistical superiority claims. Each partial sum is bounded by 49*n < 2^63, so SciPy int64 is exact for these fixtures. Independent Python-int join oracle checked every sample's complete canonical output digest.

Reproduce on Linux after installing NumPy/SciPy in a separate environment:
```bash
PYTHONPATH=src python benchmarks/sparse_frozen.py build/native/libaxiom_gtc_native.so
```

## Results (median ms, max peak RSS KiB)

| Size / input density | GTC before ms | GTC after ms | SciPy after-run ms | GTC after RSS | SciPy after RSS |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 0.784 | 0.639 | 0.850 | 97072 | 103448 |
| 64 / 10% | 13.575 | 10.500 | 3.195 | 97968 | 103836 |
| 256 / 1% | 12.629 | 12.710 | 2.167 | 98116 | 103832 |
| 256 / 5% | 217.168 | 199.829 | 23.214 | 116404 | 109216 |

All 48 completed timed samples matched the exact oracle (24 before, 24 after). The largest fixture remains ~8.6x slower than SciPy; the 256/1% fixture is essentially unchanged by the patch. No general speed or memory claim. Whole-process RSS depends on imported libraries and runtime environment, and is not a measurement of mathematical storage. Three median GTC times improved; this is exploratory paired-run evidence, not a statistically established speedup. The optimisation precomputes free-coordinate projections and uses one ordered map lookup plus hinted insertion. It retains traversal order, cancellation and transient caps, but adds a stored free-coordinate projection per B entry. The full local 108-test suite and release CTest passed after the change; new sanitizer evidence comes from CI. No ABI bump.

Before collecting data, a stale shared library lacked the batch-dot symbol; rebuilt from the dev12 native source. The combined build/test/benchmark rerun exceeded the execution window, so the benchmark was restarted separately; only complete runs retained. The native sparse path is the next focus. Do not add a compiler or Rust rewrite to explain away this negative performance result.

## Certified integer sparse fast path — 2026-12-15

Source commit: 92b5b273f31a0ad97304df1b0dd79d89b3caa1f4; comparison revision 0bbdcb9391c3e7fbf7198713dcfe81b041ef9bde. Native ABI 10 unchanged. Source/test blob hashes matched local tested files before publication.

### Implementation

Rank-two contractions with axes A[1], B[0] use a compressed-row index for B and a reusable signed-int64 row accumulator when all canonical GMP inputs are integers and K * max|A| * max|B| <= INT64_MAX. The check uses division before multiplication so the bound itself cannot overflow. Each partial sum is bounded by the sum of absolute products; there is no rounding, wrapping, approximate arithmetic or modular ambiguity. Values not certified (including fractions, INT64_MIN or larger values, and other contraction axes) use the existing general GMP kernel. Canonical row traversal, cancellation, matching-product accounting and global transient-nonzero cap are retained. Completed rows are serialized under the existing output budget; simultaneous budget violations may be reported in a different order than the general path, and no partial result is published. Inputs still use the existing decimal parsing/GMP load; compressed storage is internal, not a persistent public CSR type. Workspace is O(output columns + B rows + stored input values), not a full dense matrix.

Python SparseTensor validates in one pass, sorting only unordered input; duplicates, invalid coordinates, zeros and coefficient limits are still rejected. Rank-two native output is decoded and validated in a single pass rather than sorted/reconstructed again. Integral native sparse results are represented as Python int rather than Fraction (both are exact values accepted by the public SparseTensor contract); nonintegral results remain Fraction. This is a Python value-type detail, not a C ABI change.

An instrumented cProfile run of the initial int64 candidate showed SparseTensor construction and result decoding dominated the timed path; the native call was much smaller. Therefore we also optimized the Python boundary. Instrumented timings are diagnostic, not benchmark comparisons.

### Reproducible measurements

The original benchmark script and seed/cases remain unchanged. Two complete fresh-process runs of 24 samples each, baseline rerun and final candidate, were collected in this turn, separately from tests. The earlier intermediate candidate run is excluded from the final comparison because it overlapped tests. Baseline rerun uses the previous reviewed native/Python source; both have ABI 10. Same Linux x86_64 / Xeon Platinum 8573C / Python 3.13.5 / GCC 14.2.0 / SciPy 1.17.0 / NumPy 2.3.5 environment. Three repetitions per method per fixture; independent exact integer oracle checked all 48 samples, with the original four canonical digests unchanged. No new frozen holdout was preregistered for this batch; 160 seeded rectangular test cases are correctness evidence, not independent performance holdouts.

| Matrix / density | Previous GTC rerun ms | New GTC ms | SciPy new-run ms | GTC speedup | Previous/new GTC max RSS KiB |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 0.753010 | 0.519067 | 0.935345 | 1.45x | 97056 / 97076 |
| 64 / 10% | 9.987187 | 3.682410 | 3.280761 | 2.71x | 97952 / 97584 |
| 256 / 1% | 12.316724 | 4.126322 | 2.204578 | 2.98x | 98080 / 97716 |
| 256 / 5% | 210.376435 | 73.738916 | 22.474359 | 2.85x | 116384 / 107592 |

All new medians lower than previous GTC; largest time reduction 64.95%, max process RSS 8792 KiB (~8.59 MiB, 7.55%) lower. The prior review run (199.829 ms) also implies 2.71x acceleration; use fresh baseline rerun for the primary comparison. SciPy remains ~3.28x faster on the largest case and ~1.87x faster at 256/1%. On 64/10% GTC is ~1.12x slower; 64/1% is faster in this pilot only. Three samples per condition and shared-host noise preclude statistical/general superiority claims. Whole-process peak RSS includes interpreter and libraries; it is not direct GMP allocation accounting. RSS slightly increases on the smallest fixture, and no across-workload memory advantage is established.

Raw samples appended to [sparse-frozen.csv](sparse-frozen.csv) (96 total across both documented experiments). Complete local regression: 113/113 tests (five new methods); release and ASan/UBSan standalone CTest each passed 1/1, including fast-path cancellation and conservative-bound fallback. New tests include 160 seeded rectangular products, overflow and fraction fallback, 100000-wide sparse and empty cases, transient cap/work rejection, unsorted duplicate and malformed native result checks. Remote exact-head CI is a separate release requirement.

### Next performance gate

Profile binary input/output and result materialization separately; avoid decimal/GMP input load and text output in a compatible typed CSR interface. Add pre-frozen larger, rational and hypersparse workloads, compare conversion-inclusive and kernel-only costs, and investigate accumulator/workspace selection. Do not claim general tensor-geometry or hardware speedup. Competitive parity on the larger fixtures is not achieved; no new unrelated primitives, Rust rewrite or ABI bump.

## Persistent binary CSR extension — 2026-12-15

Source commit: eaf22268d8341aad4cc64059919b0b72947d3d70; comparison to the prior completed 92b5b273 run above (not a fresh paired baseline). Optional additive ABI 10 symbol gtc_csr_matmul_i64, with Python CSRMatrixI64 and NativeEngine.csr_matmul_i64. Older ABI 10 libraries continue to use existing text-based methods; explicit CSR API reports unavailable if the symbol is missing. All eight changed source/test/benchmark Git blobs match the locally validated files.

### Implementation and usage

```python
from axiom_gtc import NativeEngine, SparseTensor, CSRMatrixI64
e = NativeEngine("build/native/libaxiom_gtc_native.so")
a = CSRMatrixI64.from_sparse(SparseTensor((2,2), [((0,1),2)]))
b = CSRMatrixI64.from_sparse(SparseTensor((2,2), [((1,0),3)]))
c = e.csr_matmul_i64(a,b)
assert c.values.tolist() == [6]
# Reuse c as a CSR operand without converting it to text or COO.
```

Owned native-endian uint32 row offsets and column indices, int64 coefficient arrays. ctypes borrows contiguous input buffers; outputs are staged in native vectors and copied into caller-provided arrays on success, then trimmed. This is not zero-copy output. Public views are read-only; callers must not mutate backing storage via private attributes or memoryview.obj or concurrently modify buffers. C ABI pointers must be aligned, readable/writable and output buffers nonoverlapping. Native independently validates CSR dimensions, offsets, indices, nonzero values, overflow bound K*max|A|*max|B| <= INT64_MAX, and work/transient nonzero limits. INT64_MIN and uncertified bounds rejected by explicit CSR API. Binary byte budgets include row offsets, indices and coefficients. Failure leaves all caller outputs unchanged. Existing contract_sparse uses CSR automatically only for certified integer rank-two A[1] × B[0] and default byte caps; otherwise retains historical text semantics and general GMP fallback. Workspace and allocated output capacity remain additional costs; full allocator accounting, sparse-width-adaptive workspace and typed arbitrary-precision CSR remain open.

### End-to-end results (unchanged frozen script)

24 new fresh-process samples, 3 repetitions per method per fixture, independent Python-int oracle verified all. Timer includes COO construction and output materialization as before. Same environment and workload as the previous completed run; no new paired prior-GTC run in this turn. Compare cautiously across runs on this shared host.

| Matrix / density | Prior GTC ms | New GTC ms | New-run SciPy ms | GTC speedup | Previous/new GTC max RSS KiB |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 0.519067 | 0.341485 | 0.909302 | 1.52x | 97076 / 96972 |
| 64 / 10% | 3.682410 | 1.957729 | 3.465470 | 1.88x | 97584 / 97496 |
| 256 / 1% | 4.126322 | 2.516396 | 4.113973 | 1.64x | 97716 / 98260 |
| 256 / 5% | 73.738916 | 54.129248 | 34.220365 | 1.36x | 107592 / 105680 |

Largest case is 26.59% lower than the prior completed run, 3.89x lower time relative to the earlier 210.376435 ms baseline, but remains 1.58x slower than same-run SciPy. Three small-case medians beat same-run SciPy, not a robust general claim: SciPy itself varies across runs (e.g. largest median 22.47 to 34.22 ms). Largest GTC RSS 1912 KiB (~1.87 MiB) lower than prior run; 256/1% RSS increases. No uniform memory advantage. Raw data appended to sparse-frozen.csv.

### Prepared CSR operands and canonical compressed output

New script [benchmarks/csr_persistent.py](../benchmarks/csr_persistent.py), same frozen fixtures and independent exact oracle. Both libraries receive prepared CSR operands; timer includes native API invocation, validation, allocation and canonical CSR result construction (SciPy sum_duplicates/eliminate_zeros/sort_indices), not initial representation conversion or COO output materialization. Verification digest is outside the timer. Fresh process per sample, 24 samples, three repetitions per condition.

| Matrix / density | GTC ms | SciPy ms | GTC relative to SciPy |
|---|---:|---:|---:|
| 64 / 1% | 0.151264 | 0.137603 | 1.10x slower |
| 64 / 10% | 0.295827 | 0.322729 | 1.09x faster |
| 256 / 1% | 0.653498 | 0.214819 | 3.04x slower |
| 256 / 5% | 3.054784 | 1.785968 | 1.71x slower |

Largest prepared GTC API median is 3.05 ms, versus 54.13 ms with COO conversions. These scopes differ: the ratio is not a kernel speedup claim. Prepared SciPy also benefits from not converting coordinates. This isolates remaining opportunity at the Python/representation boundary. Raw [prepared-CSR samples](csr-persistent.csv). Whole-process RSS includes input preparation and verification, not just timed kernel. Seven-repeat attempt timed out without complete results; rerun with three repetitions. Subsequent experimental dense-row scan and lazy bound changes passed tests but combined benchmark timed out; reverted them to the measured source rather than publish an unmeasured gain. All 48 completed samples in the two published scopes matched the exact oracle. No new frozen performance holdouts in this batch; add independent larger/hypersparse/rational cases before further tuning.

### Validation and next work

119/119 local regression tests (six new methods), CMake install, release CTest and standalone ASan/UBSan CTest pass. 160 seeded rectangular cases with repeated operand use, byte boundary tests, overflow fallback, cancellation/caps, malformed direct ABI and unchanged output sentinel checks, optional-symbol fallback. Separate exact-head CI required for promotion. ABI 10 unchanged. Next: reduce COO conversion/materialization, avoid redundant output max scanning, adaptive row accumulator and allocation strategy, profile prepared path and benchmark independent holdouts; SIMD/multicore only with evidence. Do not equate exact int64 scope with arbitrary-precision or tensor-geometry superiority.

## Structural preflight and adaptive row kernel — 2026-12-15

Source commit ec58b09dc88ee0d0034c7b69061f0aae0942a4a2. ABI 10 unchanged. Six changed source/test/benchmark blobs match locally validated files.

### Changes and guarantees

- Count matching products before arithmetic, enforcing the exact work cap. At most min(total matching products, m*n) entries can be nonzero at any instant, so when this structural bound fits the global transient cap, omit per-product live-counter bookkeeping. Otherwise retain the counter and canonical accumulation order. This avoids redundant checks, not the resource contract.
- Choose dense row scanning when structural row work is at least ceil(n/4); the scan adds at most four column visits per matching product, with no touched-column bookkeeping in this path. Otherwise maintain touched indices and sort only those. The threshold is a heuristic, not a measured universal crossover or actual fill prediction. Empty rows skip arithmetic.
- Compute effective binary publication capacity once, reserve bounded native vectors and retain staged publication only on success. Structural preflight can change which rejection is reported first if multiple budgets are violated. Actual intermediate allocation and vector capacity remain outside logical byte caps.
- Eliminate redundant coefficient pre-scans during COO-to-CSR dispatch; only failed conversion or uncertified arithmetic can select GMP before native execution. Native-produced CSR results no longer immediately scan all output coefficients for a cached maximum; the next native call still independently validates integer bounds. For rows with more than eight output entries, use bulk Python iteration/materialization while retaining coordinate-order, range, uniqueness and nonzero checks. Small rows retain the direct validated loop. No unchecked retry after native rejection.
- 121/121 local tests passed in full verify-local.sh; after clarifying the new branch test, reran all eight CSR tests and expanded standalone release and ASan/UBSan CTest, all passed. Both dense and sparse row strategies reject transient cap 1 before cancellation and accept cap 2; direct ABI output sentinels remain unchanged on failure. Reused native result overflow and malformed small/large output row checks added. Native header and ABI unchanged.

### Matched warm-process benchmark

New script [benchmarks/csr_paired.py](../benchmarks/csr_paired.py), predeclared before code changes. Four original frozen fixtures and two added fixtures (128/3%, 512/1%, same deterministic fixture generator); five timed repetitions per method per fixture, alternating method order; one untimed warmup per method. Each revision ran in its own warm Python process, not fresh per sample. SciPy also receives canonical prepared operands in the prepared scope; conversion-inclusive methods retain coordinate result construction. Imports, fixture generation, preparation for prepared scope and verification excluded from timing. Both GTC and SciPy outputs independently compared against exact Python-int oracle after every sample. These are matched-workload runs, not statistically paired trials across revisions. Linux 6.18.64 x86_64 glibc2.41, Python 3.13.5, GCC 14.2.0, SciPy 1.17.0, NumPy 2.3.5; OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1. Source checkouts and native libraries matched the revisions. Baseline is ee58b13/eaf2226 binary CSR, not the older fresh-process baseline. Do not compare these warm-process timings directly with previous fresh-process timings.

| Matrix / density | Old end ms | New end ms | SciPy end ms | End speedup | Old prepared ms | New prepared ms | SciPy prepared ms | Prepared speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 / 1% | 0.188 | 0.152 | 0.269 | 1.24x | 0.041 | 0.036 | 0.059 | 1.15x |
| 64 / 10% | 1.481 | 1.305 | 1.366 | 1.14x | 0.310 | 0.201 | 0.180 | 1.55x |
| 256 / 1% | 2.089 | 1.937 | 1.349 | 1.08x | 0.306 | 0.249 | 0.171 | 1.23x |
| 256 / 5% | 27.465 | 17.542 | 19.137 | 1.57x | 3.445 | 2.134 | 1.876 | 1.61x |
| 128 / 3% | 1.750 | 1.603 | 1.316 | 1.09x | 0.283 | 0.223 | 0.156 | 1.27x |
| 512 / 1% | 10.274 | 9.826 | 9.070 | 1.05x | 1.819 | 1.074 | 0.704 | 1.69x |

All twelve GTC medians improved versus the warm baseline. Largest original fixture: conversion-inclusive 27.464537 -> 17.541744 ms (1.57x, 36.13% reduction); prepared 3.445208 -> 2.134085 ms (1.61x, 38.06% reduction). The new conversion-inclusive median is slightly below same-run SciPy 19.136817 ms; prepared GTC remains slower than SciPy 1.876085 ms. Added 512/1% prepared case improves 1.819047 -> 1.074327 ms (1.69x), still slower than SciPy 0.703616 ms. Five repeats and wide timing ranges (e.g. final 512/1% end 8.73-46.41 ms) do not establish stable superiority or general acceleration. All measurements include actual exact result construction in their stated scopes. Whole benchmark process peak RSS 123420 KiB baseline, 122544 KiB experimental A, 122864 KiB final; includes both libraries and verification across all fixtures, cannot isolate per-kernel memory or establish memory superiority.

[Raw warm-process samples](csr-warm-comparison.csv): 360 rows, 120 baseline + 120 experimental A + 120 final, all exact digests match. Experimental A used post-accumulation density-based emission and bulk conversion; several conversion-inclusive medians regressed, so it was superseded by structural work preflight and specialized row accumulation. A was tested locally but not committed; raw timings preserved for transparency (C++ blob 19704dce695cf174436cac810d42b7551aec2d5c, CSR Python blob c006cca9ca40e7bd9a6a5df92ab7908e0914f4d0). Added fixtures were declared before code changes but evaluated for both candidates; they are not untouched independent final holdouts. Further evaluation requires new independently selected larger/hypersparse, rational and large-integer workloads. No general exact-arithmetic, tensor-geometry or hardware superiority claim.

Reproduce with release-built matching library in each checkout:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python benchmarks/csr_paired.py build/native/libaxiom_gtc_native.so
```

Next focus: retain native CSR across chains, improve capacity allocation and conversion APIs, profile prepared multiplication and consider symbolic output-size estimation, allocation/workspace reuse and adaptive hypersparse accumulators. Full allocation accounting remains open. No unrelated primitives or ABI bump.

## Native bitset emission and tighter structural output bound — 2026-12-15

Source commit 56a76753908ee7f586d52f57e511eb0c261ca872, ABI 10 unchanged. The earlier adaptive CSR revision 21abd163 passed all five remote CI jobs (49435655097) and was fast-forwarded to stage/master. This new candidate remains subject to exact-head CI.

For row i, let p_i be matching products. A tighter upper bound on global transient live entries is S=sum_i min(p_i,n). Use S to decide whether per-product live checks can safely be omitted and to reserve output vectors once, capped by caller capacity and logical output bytes. This may reserve more storage up front than the previous heuristic; it is not an allocator-memory guarantee. For intermediate row density, track touched columns using 64-bit masks and emit set bits in increasing order; dense rows still scan directly, very sparse wide rows still sort touched columns. Mask scan is selected only when ceil(n/64)<=p_i and the dense-row threshold is not met. __builtin_ctzll is called only with nonzero masks (GCC/Clang target). Zero-product cases return canonical empty CSR after input validation and row-output byte checks. Work, exact integer arithmetic, transient caps and no-partial-publication semantics are preserved.

### Isolated native API A/B comparison

This is **not the full prepared Python API benchmark**, and not a new SciPy comparison. Full current source checkout was unavailable locally. Extracted the exact C++ CSR function from previous and candidate revisions into standalone shared libraries with identical minimal default-budget guard wrappers; verified Git blob hashes of the extracted function: baseline ec13a09ff86c28cdb3ba1d024866a1cc88f9782d; candidate 0cbb8c0f4ab6c5a7a014b306f49f23dc5de769b9. Both compiled using GCC 14.2.0, -O3 -std=c++17, with warnings as errors. Linux x86_64 glibc2.41, AMD EPYC 9V74, five visible CPUs, Python 3.13.5. Inputs and caller output buffers preallocated, direct ctypes calls include native validation, arithmetic, staging allocation and publication. Verification outside timed interval against independently computed Python integer oracle, after warmup and each timed batch. Nine alternating paired timing batches per variant/fixture, 100 calls per batch below 512 and 20 otherwise. Report median microseconds per native call. Raw data [csr-native-ab.csv](csr-native-ab.csv). Different host and timing scope from earlier whole Python/SciPy measurements; do not combine speedup ratios.

| Matrix / density | Previous native µs | New native µs | Speedup |
|---|---:|---:|---:|
| 64 / 1% | 3.702 | 3.459 | 1.07x |
| 64 / 10% | 16.015 | 12.695 | 1.26x |
| 128 / 3% | 19.295 | 14.629 | 1.32x |
| 256 / 1% | 22.399 | 17.891 | 1.25x |
| 256 / 5% | 369.066 | 288.422 | 1.28x |
| 512 / 1% | 208.233 | 77.136 | 2.70x |
| 1024 / 0.5% | 571.621 | 238.328 | 2.40x |
| 2048 / 0% | 18.213 | 10.245 | 1.78x |

All eight final median measurements improve. 144 timing batches with matching results at each batch boundary (not 144 independent full integration tests). Early experiment initially regressed on empty matrices; empty fast path added before final rerun. Initial 1024/1% fixture produced 101721 output entries and exceeded the existing 100000 cap; omitted and replaced by the documented 0.5% fixture. No new untouched holdout claim; 1024/0.5% and empty case are additional diagnostics. Nine batches and shared-host variation do not establish universal superiority. No per-kernel memory or SciPy measurement in this batch.

### Validation and reproduction

Isolated native differential harness passed 500 seeded rectangular cases and budget variants against the previous function and Python integer oracle, including 64-bit word boundaries, wide sparse rows, cancellations, work/capacity rejection, unchanged output sentinels, empty/disjoint products. Standalone candidate ASan/UBSan smoke passed. Added two integration regression methods and direct native smoke tests to the repository; full project test matrix and Rust verification must be obtained from exact-head CI, not inferred from isolated results.

```bash
git show 21abd163d08797c4ef217095f3090cc9f1ce5ff5:native/src/gtc.cpp > /tmp/old-gtc.cpp
git show 56a76753908ee7f586d52f57e511eb0c261ca872:native/src/gtc.cpp > /tmp/new-gtc.cpp
python benchmarks/csr_kernel_harness.py /tmp/old-gtc.cpp /tmp/old-gtc.so
python benchmarks/csr_kernel_harness.py /tmp/new-gtc.cpp /tmp/new-gtc.so
python benchmarks/csr_native_ab.py /tmp/old-gtc.so /tmp/new-gtc.so
```

The benchmark script also accepts full shared libraries for future integration A/B measurements. Next measure full prepared/COO APIs and independently frozen workloads on matching source checkouts; retain exact arithmetic fallback and ABI. Remaining costs include Python boundary, caller output over-allocation, staged output copy, full width row sums, validation and allocation; persistent workspaces and native-owned output are not implemented here.

## Certified direct CSR output — 2026-12-15

Source commit ebae4aa3702af41445ab4f9b09ef6ff933169db0. ABI 10 unchanged. Prior bitset exact-head CI passed on 1eac18e2 (49452085190); promotion through stage/master is independent of the new candidate.

For output structural upper bound S=sum_i min(p_i,n), let Q=min(caller capacity, floor((output byte cap - row offset bytes)/12)). When S<=Q (and capacity<=transient entry cap, already validated), all output and transient entry limits are certified before arithmetic. Work and integer bounds are independently preflighted. Allocate all row scratch, bit masks, and touched-index capacity (max_i min(p_i,n)) before writing caller buffers. Then write result entries directly, skipping staged output allocation and copying. The supported GCC/libstdc++ sort of trivial indices is in-place; the direct path relies on no allocation/throw during emission, arithmetic or sort. Caller pointers remain trusted, aligned, nonoverlapping and unmodified by concurrent callers. If the bound cannot certify capacity, keep staging and rejection checks; failure leaves output sentinels unchanged. Empty input row offsets are validated by an all-zero scan, not skipped. No persistent workspace cache retained.

### Isolated native API comparison

Same existing harness and eight fixtures as prior native A/B, exact extracted kernel suffixes verified by Git blob hashes: baseline 0cbb8c0f4ab6c5a7a014b306f49f23dc5de769b9, candidate b734e81f42db908ff476dfc7603a9ff53d90ac21. Linux x86_64 AMD EPYC 9V74, five visible CPUs, GCC 14.2.0, -O3 C++17, Python 3.13.5. Both libraries use identical minimal default-budget guard; inputs and caller outputs preallocated. Nine alternating paired timing batches per variant, 100 calls per batch below 512 and 20 otherwise; output checked against Python-int oracle after every batch. Raw [144 timing batches](csr-direct-ab.csv), hash f752ebbef677240bf6db873032e5acc8059bb534. Median microseconds per direct native call; not full API or new SciPy performance.

| Matrix / density | Previous native µs | New native µs | Speedup |
|---|---:|---:|---:|
| 64 / 1% | 4.481 | 3.891 | 1.15x |
| 64 / 10% | 13.469 | 12.277 | 1.10x |
| 128 / 3% | 14.779 | 14.508 | 1.02x |
| 256 / 1% | 21.168 | 18.558 | 1.14x |
| 256 / 5% | 314.711 | 263.204 | 1.20x |
| 512 / 1% | 89.958 | 75.800 | 1.19x |
| 1024 / 0.5% | 305.198 | 238.617 | 1.28x |
| 2048 / 0% | 10.338 | 3.245 | 3.19x |

All eight medians lower in this run; 128/3% improvement is only ~2%, and timings have substantial overlap. Largest nonempty case 305.20 -> 238.62 µs (1.28x); 2048 empty 10.34 -> 3.25 µs (3.19x). No statistical superiority or physical-memory claim. First thread-local scratch cache experiment regressed seven of eight medians; discarded. Initial direct path regressed empty case; all-zero offset validation added before final measurement. Separate from prior Python/SciPy comparisons; do not multiply speedups across timing scopes.

### Validation

500 seeded rectangular cases and budget variants passed against prior native function and exact Python-int oracle, checking unchanged outputs on rejection. Targeted isolated ASan/UBSan smoke passed for direct/staged outputs, work and output-byte rejection, exact byte boundary, invalid empty offsets and wide sparse mask boundaries. Two new full-project Python methods and native smoke cases committed; full project checkout unavailable locally, so rely on remote full exact-head CI for integration. Source suffix hash verified; no claim of local full-suite count. New test files are CI candidates. Reproduce using the existing csr_kernel_harness.py and csr_native_ab.py with the prior 1eac18e2 and new source commit. The scratch-cache experiment is not part of the published code. Future work: full matched Python and SciPy measurements, explicit reusable workspace API only if benchmarked benefit, native chain execution, physical allocation accounting, independent workloads. No new unrelated primitives or ABI bump.

## Reusable symbolic CSR multiplication schedules — 2026-12-15

Source commit 443f975290d0432947d959767480bc60a765d31c. Optional additive ABI-10 symbols: gtc_csr_plan_create, gtc_csr_plan_execute, gtc_csr_plan_free. Python entry point NativeEngine.prepare_csr_i64, returns CSRPlanI64 context manager. No existing ABI or unplanned API change. Previous direct-output exact-head CI passed on 8b1f060 (49453245439).

### Design and bounded semantics

A plan captures the fixed canonical nonzero coordinate patterns of two compatible CSR matrices, not numeric coefficients. It constructs sorted symbolic output support, a per-A-entry range of matching products and a compact pair (B coefficient index, output slot) for each matching term. Native execution independently verifies all values, lengths, exact work and conservative int64 partial-sum bound; it then evaluates the schedule without row searches or output sorting. Numeric output cancellation is allowed; replacement input values must remain nonzero and follow the original coordinate order. Pattern changes require a new plan. No automatic substitution of this API for general sparse contraction. The existing GMP/text fallback and unplanned CSR remain available.

The preparation cap is min(requested work, 1,000,000 matching products), and symbolic output support is at most 100,000 entries. The retained term schedule uses 8 bytes per term on the tested target plus uint32 row/column and per-A-entry offsets, vector capacity and object overhead. Execution allocates int64 scratch for symbolic output slots. The plan's symbolic support must fit the transient cap, output capacity and output byte budget even when numeric cancellation would produce fewer entries. This is intentionally more conservative than unplanned CSR. Input-byte budgets count pattern arrays at preparation and numeric arrays at execution; output budgets count symbolic output bytes at execution; retained plan memory, scratch and allocator overhead are not fully charged. All numeric validation and scratch allocation precede publication; failure leaves outputs unchanged. The native handle is immutable and reusable concurrently with separate buffers and no concurrent free. The Python context manager serializes execute/close, retains default value arrays, supports explicit replacement array('q') values, and frees the handle once. Do not mutate/resize underlying buffers during calls or use invalid raw handles. No global plan cache or unbounded retained-memory guarantee; caller controls lifetime.

Example:
```python
with engine.prepare_csr_i64(a_csr, b_csr) as plan:
    result = plan.execute()
    # Optional: plan.execute(new_a_values, new_b_values)
    # array('q') values, in the original canonical entry order.
```

### Repeated fixed-pattern native comparison

Exact previous kernel suffix b734e81f42db908ff476dfc7603a9ff53d90ac21 and appended symbolic kernel blob 7bf86ccfecf5a31b5f9598d590a3bb8693f4d65a verified; both paths built in the same isolated shared library using the existing default-budget guard, GCC -O3, C++17, with warnings as errors. Benchmark script [benchmarks/csr_plan_ab.py](../benchmarks/csr_plan_ab.py). Existing eight deterministic fixtures unchanged. Nine alternating batches of repeated native calls per execution method, 100 calls per batch below 512 and 20 otherwise; identical preallocated inputs and caller output buffers. Nine separate plan creation timings (creation only, excluding free); median microseconds. Oracle verification after every timed batch, with Python integers. Preparation amortization is an estimate based on median preparation/(unplanned-planned) and rounded up; excludes destruction and Python object overhead. Empty case timing difference is small and not a reason to use plans for empty products.

| Matrix / density | Unplanned µs | Planned µs | Prepare µs | Execution speedup | Estimated break-even calls |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 3.646 | 1.994 | 3.105 | 1.83x | 2 |
| 64 / 10% | 12.146 | 6.725 | 22.944 | 1.81x | 5 |
| 128 / 3% | 14.330 | 6.512 | 22.013 | 2.20x | 3 |
| 256 / 1% | 17.438 | 7.602 | 22.334 | 2.29x | 3 |
| 256 / 5% | 260.923 | 93.866 | 1191.242 | 2.78x | 8 |
| 512 / 1% | 79.783 | 41.166 | 278.126 | 1.94x | 8 |
| 1024 / 0.5% | 232.111 | 89.339 | 614.710 | 2.60x | 5 |
| 2048 / 0% | 3.307 | 2.842 | 14.452 | 1.16x | 32 |

All eight execution medians improved; largest gain on 256/5% is approximately 2.78x (260.92 -> 93.87 µs), with preparation ~1.19 ms recovered after approximately eight executions. On 1024/0.5%, ~2.60x and about five calls. One-off operations may be slower once preparation is included. This is direct native timing, not complete Python API or SciPy comparison; no new whole-process memory result. Shared-host variation and the reuse workload restrict generalization. [Raw timing data](csr-plan-ab.csv): 216 records, 144 verified execution timing batches and 72 preparation timings. No claim that every preparation timing separately executed an oracle.

### Validation and reproduction

Isolated differential harness: 500 seeded rectangular patterns, three nonzero coefficient sets each (1,500 exact oracle comparisons), per-case work/capacity/length rejection and unchanged output checks, 320 concurrent native executions. Standalone ASan/UBSan smoke passed, including overflow, zero coefficient rejection, malformed pattern, empty plan and exact symbolic output-byte boundary. Three Python integration test methods and direct native smoke added; full repository checkout unavailable locally, so actual full Python/native/Rust CI remains required. Python wrapper syntax compiled locally; no local full-integration or Python-level timing claim. Reproducible validation script [benchmarks/csr_plan_validate.py](../benchmarks/csr_plan_validate.py). Existing isolated kernel harness includes the appended plan section when extracting the CSR suffix. Run after building the full native library or isolated harness:
```bash
python benchmarks/csr_plan_ab.py build/native/libaxiom_gtc_native.so
python benchmarks/csr_plan_validate.py build/native/libaxiom_gtc_native.so
```

Next compare full Python APIs, measure retained schedule/scratch allocations and break-even across independent sparsity patterns, then investigate native sparse matrix-chain execution and safe fusion. Do not automatically cache all plans or claim improvement for arbitrary precision, changing sparsity patterns, or single execution.

## Faster symbolic preparation and numeric validation — 2026-12-15

Source commit 6669e9ef66bed5a5eaf3bd6549dc8ac77ed21cd6. ABI 10 unchanged. Prior symbolic-plan exact-head CI passed on 36081a7 (49454212562).

Symbolic preparation now preflights matching-product counts per row, uses their sum to reserve bounded output/term vectors, and skips workspace creation entirely for zero matching products. For rows with at least ceil(n/64) products, use bitset enumeration of the sorted symbolic support instead of sorting touched columns. Sparse wide rows still sort. Canonical term order, fixed-pattern schedule, work/capacity semantics and public API unchanged. Structural reservation can allocate more upfront; no allocator-memory reduction claim. Numeric validation aggregates zero detection and the maximum unsigned magnitude, then rejects invalid coefficients in one check. Unsigned subtraction represents the magnitude of INT64_MIN without undefined signed negation; that magnitude is rejected before computation. Every value is still checked, even if it has no matching product. No arithmetic bound is weakened.

### Matched native-plan A/B

Same eight deterministic fixtures and direct ctypes interface as prior plan study, now old vs optimized planned execution and preparation. Extracted old plan suffix blob 7bf86ccfecf5a31b5f9598d590a3bb8693f4d65a and new suffix e4e36a4fc272473e780bb193af4acb01292bfe9e; common unplanned kernel and default-budget guard unchanged. GCC 14.2.0, -O3 C++17 with warnings as errors, Linux x86_64 AMD EPYC 9V74, five visible CPUs, Python 3.13.5. Separate local shared libraries. Nine preparation timings per variant (free excluded) followed by nine alternating execution batches per variant, 100 calls per batch below 512 and 20 otherwise, preallocated caller outputs. Verify exact Python integer oracle after each warmup and timed execution batch. Medians in microseconds, not full Python API or SciPy timings.

| Matrix / density | Old prepare µs | New prepare µs | Prepare gain | Old execute µs | New execute µs | Execution gain |
|---|---:|---:|---:|---:|---:|---:|
| 64 / 1% | 3.676 | 3.536 | 1.04x | 1.897 | 1.833 | 1.04x |
| 64 / 10% | 27.972 | 15.773 | 1.77x | 6.626 | 6.044 | 1.10x |
| 128 / 3% | 20.250 | 15.864 | 1.28x | 6.569 | 5.628 | 1.17x |
| 256 / 1% | 19.089 | 19.038 | 1.00x | 7.264 | 5.938 | 1.22x |
| 256 / 5% | 958.043 | 230.515 | 4.16x | 73.552 | 65.276 | 1.13x |
| 512 / 1% | 273.589 | 95.543 | 2.86x | 37.285 | 30.829 | 1.21x |
| 1024 / 0.5% | 623.633 | 344.004 | 1.81x | 68.823 | 61.049 | 1.13x |
| 2048 / 0% | 14.982 | 12.749 | 1.18x | 2.809 | 2.838 | 0.99x |

All eight preparation medians lower, seven execution medians lower; empty execution 2.809 -> 2.838 µs (~1% slower, plausibly noise). 256/5% preparation 958.043 -> 230.515 µs (4.16x, 75.94% reduction), execution 73.552 -> 65.276 µs (1.13x, 11.25% reduction). 512/1% preparation 273.589 -> 95.543 µs (2.86x), execution 37.285 -> 30.829 µs (1.21x). No general superiority or statistically rigorous speed claim. Separate matched run from previous plan/unplanned timings; do not combine ratios. Raw [288 timing records](csr-plan-preparation-ab.csv): 144 oracle-verified execution batches and 144 creation measurements; SHA 7c253ae75038b8e609a517a416e2f99dc63a08f1. No per-kernel memory or new external baseline measured. Group-by-output arithmetic, packed index/int32 variant and caller-output scratch variants were explored but not retained because execution results were not consistently better. This candidate keeps the existing term schedule.

### Verification and reproduction

Isolated differential harness: 500 seeded rectangular patterns, three changed coefficient sets each (1500 exact oracle comparisons), rejection/sentinel checks and 320 concurrent executions passed. Isolated ASan/UBSan smoke passed, including explicit INT64_MIN rejection and unchanged output checks. Full repository checkout unavailable locally; integration CI required. Source suffix and CSV Git hashes matched local tested files. The added full-project smoke assertion is a CI candidate. No ABI bump or new public API.

Reproduce with full builds or isolated suffix harness on both revisions:
```bash
git show 36081a7dc5fc1b645b493bc9fb331becbe976ed9:native/src/gtc.cpp > /tmp/old-plan.cpp
git show 6669e9ef66bed5a5eaf3bd6549dc8ac77ed21cd6:native/src/gtc.cpp > /tmp/new-plan.cpp
python benchmarks/csr_kernel_harness.py /tmp/old-plan.cpp /tmp/old-plan.so
python benchmarks/csr_kernel_harness.py /tmp/new-plan.cpp /tmp/new-plan.so
python benchmarks/csr_plan_preparation_ab.py /tmp/old-plan.so /tmp/new-plan.so
```

Future work: full Python API and matched external benchmark; retained schedule allocation measurement; native sparse chains and fusion with explicit semantics. This change is scoped to symbolic CSR preparation and validation, not compiler lowering or native chain execution.

## Native right-associated sparse matrix-chain vector action — 2026-12-15

Source commit 864fcd9efae161a930b64c566e0fad8d9c5cfde8. Additive ABI-10 symbol gtc_csr_chain_apply_i64 and Python NativeEngine.csr_chain_apply_i64. Prior optimized symbolic preparation exact-head CI passed on 9a17ecc (49455275585). This is a specialized chain-vector operation, not a general sparse matrix-matrix chain compiler or an automatic planner.

### Design and resource contract

Evaluate A0 @ (A1 @ (... @ v)) with 1..128 compatible canonical CSR matrices, using two reusable-within-call dense int64 work vectors sized by the widest dimension (at most 100,000). Avoid intermediate CSR objects, indices, row offsets and cross-language calls. The final result is a dense int64 vector. All matrix patterns and nonzero coefficients are validated once per call; initial vector may contain zeros. The cumulative work budget charges every stored matrix coefficient, including those multiplied by zero (conservative for zero-vector shortcuts). The aggregate input-byte budget counts all CSR payloads and the dense vector; pointer arrays and metadata are not charged. The output-byte budget must cover one dense vector of the widest dimension, including the initial input width; actual two-buffer storage and allocator overhead are not fully charged. This contract intentionally differs from the per-product CSR nonzero and output-byte caps.

For each stage, independently certify max row nnz * max absolute matrix coefficient * max absolute current vector value <= INT64_MAX, using division before multiplication. The absolute bound covers all intermediate products and partial sums. Unsigned magnitude handles INT64_MIN safely and rejects it; conservative rejection can occur even if cancellation would fit. Update the vector maximum during row accumulation. If any stage fails, the caller output is unchanged. No approximation, implicit fallback, reordering or reassociation. Only trusted, aligned, correctly sized and non-mutated raw arrays. No retained plan, no shared workspace cache, no parallel kernel.

Example:
```python
from array import array
result = engine.csr_chain_apply_i64(
    [a_csr, b_csr, c_csr],
    array("q", [1, 2, 3]),
    max_multiplications=1_000_000,
)
```

All inner dimensions must match, and the final matrix must have three columns for this example. The Python wrapper returns an array('q') and raises NotImplementedError if an older ABI-10 library lacks the optional symbol. The new path does not replace the existing general GMP kernels.

### Matched chain-vector native API comparison

Seven deterministic nonempty cases and one empty case. Square fixtures use the indicated dimension, density and chain length; rectangular case dimensions [32,128,64,256,16] at 3%. Both algorithms evaluate the identical right-associated expression and produce the same dense vector. Baseline: repeated calls to the current unplanned CSR matrix multiplication function with a one-column CSR operand, preallocated alternating CSR buffers, and final dense materialization. Candidate: one native chain action call with prepared descriptors and preallocated dense output. Both exclude Python input fixture generation, conversion to native arrays and argument preparation outside each timed callable; baseline includes successive ctypes invocations and final dense materialization. Candidate includes all per-call validation, dense scratch allocations and computation. Thus this measures specialized direct-ctypes chain API execution, not a pure kernel comparison or complete public Python API performance.

Exact extracted previous symbolic suffix e4e36a4fc272473e780bb193af4acb01292bfe9e and appended chain code blob 7eb32f4b9566e04feaf33150b85dd4f5a414d456 verified. Isolated native shared library with common minimal default-budget guard, GCC 14.2.0 -O3 C++17, warnings as errors, Linux x86_64 AMD EPYC 9V74, five visible CPUs, Python 3.13.5. Nine alternating batches per method and case, 50 calls per batch at max dimension <=256, otherwise 20. Both warmed up, oracle checked after each batch using independently computed Python arbitrary-precision integers. Medians in microseconds.

| Matrix / density | Matrices | Sequential CSR µs | Native chain µs | Speedup |
|---|---:|---:|---:|---:|
| 64 / 1% | 8 | 45.552 | 4.749 | 9.59x |
| 64 / 10% | 4 | 47.501 | 9.106 | 5.22x |
| 256 / 1% | 4 | 112.809 | 15.297 | 7.37x |
| 256 / 5% | 4 | 203.107 | 58.712 | 3.46x |
| 512 / 1% | 8 | 441.476 | 108.025 | 4.09x |
| 1024 / 0.5% | 4 | 564.003 | 107.133 | 5.26x |
| 2048 / 0% | 4 | 399.320 | 26.626 | 15.00x |
| rectangular / 3% | 4 | 35.366 | 7.688 | 4.60x |

All eight medians improved. Nonempty case gains range from 3.46x to 9.59x; the largest square nonempty fixture 1024/0.5%, four matrices, improved from 564.003 to 107.133 µs (5.26x). Empty case 14.997x, not representative of nonempty arithmetic. These results do not generalize to full matrix-matrix chains, arbitrary-precision arithmetic, arbitrary sparsity, or comparisons with SciPy's specialized matvec. No new external competitive baseline, allocator/RSS measurement or full public Python API timing in this batch. Do not combine with earlier multiplication or plan speedups. [Raw timing data](csr-chain-ab.csv), 144 records, SHA 6e699bd79fa22c5d06fb92d14f49fa5ee1bc840e. Nine batches and host noise limit statistical claims.

### Verification and reproduction

Isolated differential harness passed 500 seeded rectangular chains and 320 additional concurrent independent chains, comparing both native methods to exact integer oracle and checking insufficient aggregate work rejection with unchanged output. Isolated ASan/UBSan smoke passed (late-stage overflow, INT64_MIN, malformed offsets, zero values, work and output-byte boundaries). Python wrapper and three integration methods syntax-compiled locally; full checkout unavailable locally, so the complete native/Python/Rust matrix, including aggregate input-byte boundary tests, is subject to remote CI. Source/benchmark/test transfer blob hashes verified. Native ABI version unchanged.

```bash
python benchmarks/csr_chain_ab.py build/native/libaxiom_gtc_native.so
python benchmarks/csr_chain_validate.py build/native/libaxiom_gtc_native.so
```

For isolated reproduction, extract the current CSR suffix via benchmarks/csr_kernel_harness.py. Next: matched SciPy sparse-matrix-vector chain benchmark and full API evaluation, measure dense-workspace costs and develop an adaptive sparse-vector path for very wide hypersparse stages; only then extend to general matrix-matrix chains, safe fusion and measured geometry-guided planning.

## Adaptive chain validation and direct final vector — 2026-12-15

Source commit 27876a1b0976779d025e4ac9b7573ed4d6ec49d4. No ABI or public API change. Previous chain-vector exact-head CI passed on 190f926 (49456094256).

### Implementation

Keep the same right-associated CSR chain and exact conservative int64 bounds, aggregate stored-coefficient work, input bytes and widest-vector output-byte contract. Stack metadata replaces two small heap arrays. For empty matrices verify all-zero offsets in one scan. When nnz <= floor(rows/4), aggregate row monotonicity and maximum width before accessing any indices; monotone endpoints certify all offsets. Check column range in a flat pass, and skip per-row uniqueness traversal only if maximum row width <=1. Otherwise use merged row validation and maximum-width tracking, and check the last column's range plus strict increasing order (which certifies all columns). Coefficients and initial vector retain independent validation.

Borrow the initial vector instead of copying it. Use one uninitialized allocation for two alternating dense scratch vectors (every consumed entry is written first). For one matrix, allocate no scratch. After every input has been checked and the final-stage arithmetic bound certified, write directly into the caller's final output. No remaining allocation or rejection path exists in that loop. A zero current vector or zero matrix at the currently evaluated stage allows early zero publication, since all remaining stages multiply zero. Do not short-circuit a left zero matrix before evaluating right-hand stages: their overflow rejection still applies. No raw pointer aliasing or concurrent mutation allowed under existing C ABI contract. Intermediate scratch bytes are still not fully charged; no measured RSS or allocator reduction.

### Matched native-chain comparison with SciPy specialized matvec

Same eight chain fixtures as prior benchmark plus two diagnostic configurations defined before the candidate comparison: wide = [10000,10000,10000] at 0.001% density; dense-row = [128,128,128,128] at 20%. Nine alternating batches per method and case; 100 calls per batch at max dimension <=256, else 30. Inputs, descriptors, and GTC caller outputs preallocated outside timing. Both GTC methods include validation, scratch allocation and computation; SciPy uses prepared int64 CSR operands and successive specialized A @ vector calls, including allocation of each returned vector. This is a comparison of the respective prepared-operand APIs (direct ctypes GTC vs Python SciPy), not pure machine-code throughput, nor a full public Python GTC API or conversion-inclusive comparison. Both evaluate identical right association. Each returned vector checked after warmup and timed batches against independent Python integer oracle; fixture values and row-length bounds ensure int64 partial sums fit. No new untouched holdout: the two added cases were used to choose the adaptive validation variant.

GCC 14.2.0, -O3 C++17 with warnings as errors, Linux x86_64 AMD EPYC 9V74, five visible CPUs, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0; single-thread environment variables. Full checkout unavailable locally, so the exact extracted old/new chain kernel suffixes (Git blobs 7eb32f4b9566e04feaf33150b85dd4f5a414d456 and 0a71f0fe72ec659c376319a315f5995e21dcc868) compiled with the common isolated default-budget guard and same preceding CSR code. Median microseconds per complete chain.

| Case / density | Matrices | Old GTC µs | New GTC µs | SciPy µs | GTC speedup |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 8 | 4.802 | 4.341 | 18.019 | 1.11x |
| 64 / 10% | 4 | 7.847 | 5.376 | 10.259 | 1.46x |
| 256 / 1% | 4 | 14.143 | 10.473 | 12.506 | 1.35x |
| 256 / 5% | 4 | 49.081 | 26.828 | 19.578 | 1.83x |
| 512 / 1% | 8 | 89.753 | 53.683 | 38.043 | 1.67x |
| 1024 / 0.5% | 4 | 89.692 | 53.863 | 28.677 | 1.67x |
| 2048 / 0% | 4 | 24.071 | 4.943 | 16.519 | 4.87x |
| rectangular / 3% | 4 | 6.720 | 5.572 | 10.989 | 1.21x |
| wide / 0.001% | 2 | 88.395 | 49.775 | 25.384 | 1.78x |
| dense-row / 20% | 3 | 33.840 | 20.144 | 13.170 | 1.68x |

All ten new GTC medians lower: nonempty gains 1.11–1.83x, empty 4.87x. 256/5%: 49.081 -> 26.828 µs (1.83x, 45.34% reduction); wide: 88.395 -> 49.775 µs (1.78x). Five medians lower than SciPy, including empty; five slower (largest square, wide and dense-row among them). 1024/0.5% remains about 1.88x slower than SciPy. Do not multiply this gain with earlier generic CSR/chain speedups or claim universal competitive superiority. Nine batches, shared-host noise, different allocation/validation contracts and diagnostic selection limit generalization. [Raw timing data](csr-chain-adaptive-ab.csv), 270 rows, SHA bac3577df06e99f76e89d001a9d78f3671704632. The four-accumulator experiment was not retained: no consistent additional benefit. Separate flat pattern validation helped wide cases but regressed denser cases relative to the merged-pass variant; retain adaptive choice.

### Verification and reproduction

Isolated differential harness passed 500 seeded chains and 320 concurrent independent cases, exact oracle, aggregate work and unchanged-output checks. Standalone ASan/UBSan smoke passed, plus new malformed hypersparse offsets, duplicate/out-of-range columns, invalid coefficients with zero input, and right-stage overflow despite a left empty matrix. Added full-project Python and native regression checks. Full integration CI required; no local full-suite count. Candidate suffix and CSV hashes verified. Reproduction script adds explicit conservative fixture bound assertions and accepts two library paths:
```bash
git show 190f92660702c0303335f45499a5f3c615a87ef4:native/src/gtc.cpp > /tmp/old-chain.cpp
git show 27876a1b0976779d025e4ac9b7573ed4d6ec49d4:native/src/gtc.cpp > /tmp/new-chain.cpp
python benchmarks/csr_kernel_harness.py /tmp/old-chain.cpp /tmp/old-chain.so
python benchmarks/csr_kernel_harness.py /tmp/new-chain.cpp /tmp/new-chain.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_adaptive_ab.py /tmp/old-chain.so /tmp/new-chain.so
```
For a full integration comparison use matching full release libraries instead. Next: immutable prepared numeric chain descriptors to amortize validation with a changed vector, independent full Python benchmark and allocation measurements; adaptive sparse intermediate vectors, general matrix-matrix chains and geometry-guided fusion remain open.

## Immutable prepared numeric chain plans — 2026-12-15

Source commit 68f1082a4566742024e3907d01e7ac027692dfdc. Additive ABI-10 symbols gtc_csr_chain_plan_create, gtc_csr_chain_plan_execute and gtc_csr_chain_plan_free. Python NativeEngine.prepare_csr_chain_i64 returns CSRChainPlanI64. Prior adaptive chain exact-head CI passed on cf19f163 (49457320836). Existing unplanned and general GMP paths are unchanged.

### Design and bounded semantics

A prepared chain owns a snapshot of all validated original CSR patterns and numeric coefficients for 1..128 compatible matrices. Preparation charges the original CSR payload and aggregate stored-coefficient work, verifies canonical structure, coefficients and limits, and caches maximum absolute coefficients and row widths. No caller buffer is retained. The source matrices may be released or changed after preparation; changes do not affect the snapshot. No automatic global cache. To change matrix coefficients or structure, prepare a new plan.

For stages with at most floor(m/4) nonempty rows, store only their row numbers and compact offsets; empty matrices retain no row/column/value arrays. Other stages retain full CSR. This changes neither row order nor arithmetic. A compact stage clears its dense output vector and evaluates only nonempty rows. Preparation reports logical retained array bytes (excluding object metadata, vector capacity, allocator overhead and scratch). This payload does not exceed the original CSR payload under the chosen threshold. Copies are still additional memory when the original matrices remain alive; no total-process-memory reduction is claimed.

Execution validates each changing dense int64 vector, charges its input bytes and one widest-vector output budget, and rechecks the full chain work count. Each stage independently certifies the same max-row-width * max-absolute-matrix-value * max-absolute-current-vector-value bound as the unplanned chain. Reject INT64_MIN or uncertified partial sums before arithmetic. Two dense scratch vectors in one allocation for multi-stage nonzero cases; final stage writes directly only after all potential failure checks. Zero shortcuts follow right-to-left evaluation order and do not hide an overflowing right stage. Failure leaves caller output unchanged. Immutable native handle can be shared across concurrent executions with separate output buffers, no concurrent free. Python context manager serializes execute/close and frees once. Raw handles and buffer lengths remain trusted. No concurrent mutation of input arrays during creation/execution. No implicit arbitrary-precision fallback or general matrix-matrix chain implementation.

Example:
```python
from array import array
with engine.prepare_csr_chain_i64([a_csr, b_csr]) as plan:
    y1 = plan.execute(array("q", [1, 2, 3]))
    y2 = plan.execute(array("q", [3, 2, 1]))
    print(plan.retained_payload_bytes)
```
The last matrix must have three columns in this example. Close explicitly or use the context manager. Optional symbol absence raises NotImplementedError. A plan prepared with an explicit larger work cap must also receive a sufficient cap on execution.

### Matched prepared-operand API comparison, changing vectors

All ten fixtures from the prior adaptive chain benchmark plus two configurations fixed before this implementation comparison: holdout-wide = [4096,4096,4096,4096] at 0.02%, holdout-rect = [96,256,32,128] at 12%. Four deterministic vectors per fixture, varied during each timing batch. All four outputs verified against independent Python arbitrary-precision integer oracle before timing, final output checked after each batch. Conservative bounds independently ensure int64 partial sums fit in both libraries.

Both GTC methods use preallocated raw input/output arrays and prepared ctypes arguments. Unplanned includes repeated matrix validation; prepared includes new-vector validation, allocation of scratch and computation but excludes snapshot creation. SciPy uses preconstructed int64 CSR matrices and successive specialized A @ vector calls, including allocation of each result. Matrix/vector conversion and output verification are outside all timed paths. This is a prepared-operand API comparison, not a pure kernel or full public Python API comparison; GTC caller outputs are reused while SciPy allocates. Nine alternating execution batches per method and fixture, 100 calls per batch when widest dimension <=256, otherwise 32. Nine separate plan creation timings, excluding free and original operand conversion. Estimated break-even relative to unplanned GTC = ceil(median preparation/(median unplanned - median prepared)), excludes destruction and Python overhead.

Same isolated build containing exact prior chain suffix 0a71f0fe72ec659c376319a315f5995e21dcc868 and new plan suffix 6bd57de00c4271e73fb47a2fc3446a02287d6a3d, minimal default-budget guard, GCC 14.2.0 -O3 C++17 with warnings as errors, Linux x86_64 AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, single-thread environment variables. Full repository checkout unavailable locally. All timings below in microseconds per complete chain (prepare is per plan).

| Case / density | Matrices | Unplanned µs | Prepared µs | SciPy µs | Prepare µs | Speedup | Break-even calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 / 1% | 8 | 4.622 | 1.693 | 19.789 | 8.333 | 2.73x | 3 |
| 64 / 10% | 4 | 6.688 | 2.199 | 12.512 | 9.394 | 3.04x | 3 |
| 256 / 1% | 4 | 11.955 | 3.574 | 14.576 | 15.684 | 3.34x | 2 |
| 256 / 5% | 4 | 29.403 | 9.008 | 22.878 | 58.718 | 3.26x | 3 |
| 512 / 1% | 8 | 62.641 | 17.315 | 45.311 | 109.264 | 3.62x | 3 |
| 1024 / 0.5% | 4 | 62.380 | 20.625 | 30.550 | 117.146 | 3.02x | 3 |
| 2048 / 0% | 4 | 5.992 | 2.723 | 17.617 | 21.873 | 2.20x | 7 |
| rectangular / 3% | 4 | 5.690 | 2.150 | 12.090 | 7.351 | 2.65x | 3 |
| wide / 0.001% | 2 | 54.051 | 14.043 | 22.399 | 99.419 | 3.85x | 3 |
| dense-row / 20% | 3 | 19.851 | 6.404 | 13.742 | 43.194 | 3.10x | 4 |
| holdout-wide / 0.02% | 3 | 77.122 | 23.785 | 27.425 | 101.362 | 3.24x | 2 |
| holdout-rect / 12% | 3 | 10.760 | 3.583 | 10.216 | 21.742 | 3.00x | 4 |

All twelve prepared medians lower than unplanned and same-run SciPy. Nonempty gains 2.65–3.85x against unplanned GTC. Wide 10000/0.001%: 54.051 -> 14.043 µs, versus SciPy 22.399 µs, logical retained payload 39,200 vs original 104,008 bytes (62.31% smaller; not RSS). Largest square nonempty original fixture 1024/0.5%: 62.380 -> 20.625 µs versus SciPy 30.550 µs, preparation 117.146 µs. Preparation and retained snapshot memory are real costs. No claim that all one-off operations beat SciPy or unplanned; nine batches, shared-host variability, distinct allocation/validation contracts and small synthetic workload set limit generalization. New configurations are additional predeclared diagnostics, not a separate external independent evaluation. No new full Python timing or physical memory measurement. Do not multiply this gain with prior comparisons.

[Raw timing data](csr-chain-plan-ab.csv): 432 rows, 324 execution timing batches and 108 preparation measurements, Git blob 872b4ac27f46e3f70f7834184db1ac4fadf67c4d.

### Verification and reproduction

Isolated differential harness passed 500 seeded rectangular chains, three changing vectors plus a post-source-mutation vector each (2,000 exact comparisons), 320 concurrent executions sharing one immutable native handle, work/length/creation rejection and unchanged-output checks. Standalone ASan/UBSan smoke passed, including ownership, compact rows, output byte boundary, invalid INT64_MIN, and right-stage overflow despite left zero. Added four Python integration methods and native smoke tests; source syntax compiled, native plan source/benchmark/test transfer hashes verified. Full local checkout unavailable, so full Python/native/Rust CI remains required; no claimed full local-suite count.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_plan_ab.py build/native/libaxiom_gtc_native.so
python benchmarks/csr_chain_plan_validate.py build/native/libaxiom_gtc_native.so
```

The existing csr_kernel_harness.py also extracts the appended prepared-chain implementation for isolated reproduction. Next: complete public Python A/B and per-plan physical allocation measurements; prepared-chain batched vectors with bounded scratch reuse, adaptive sparse intermediates and general sparse matrix-matrix chains. No claim of compiler-level fusion or general tensor-geometry advantage.

## Batched prepared-chain execution and runtime AVX-512 — 2026-12-15

Source commit 72087f47b1a901945feceb60f18113e5f8a4d490. Optional additive ABI-10 symbol gtc_csr_chain_plan_execute_batch and Python CSRChainPlanI64.execute_batch. Prior immutable prepared-chain exact-head CI passed on 2f074be (49458210143). Existing single-vector, unplanned and general GMP paths are unchanged.

### Design, exactness and resource contract

Apply a fixed immutable matrix chain to a block of 1..128 dense int64 vectors, packed row-major (coordinate i, vector j at i*count+j); output uses the same layout. Reuse the owned matrix pattern and coefficients across all lanes and stages. One native invocation and at most one scratch allocation containing two widest-dimension blocks for a multi-stage nonzero call. Compact stages zero-fill once and evaluate only nonempty rows; compute the next maximum from actual computed row sums, not a second scan over the dense intermediate block. Portable scalar loop specializes counts 4, 8 and 16 and handles every other supported count. On x86-64 GCC/Clang, select AVX-512F+DQ only after runtime CPU feature checks; vectorize magnitude discovery and stage arithmetic for counts 8 and 16, retaining the scalar path for other counts. Compile with -DGTC_DISABLE_BATCH_SIMD to force portable code. No globally raised ISA requirement, no parallel threads, no approximate arithmetic.

The original conservative exact int64 stage bound is checked using the maximum magnitude across the entire block. Because the matrices are shared, this is equivalent to requiring the individual conservative bound for every lane. The bound covers each product and partial sum in canonical coefficient order. SIMD multiply-low and addition are exact under that proof, with no overflow or wrap in accepted computations; unsigned magnitude handles INT64_MIN and rejects it before computation. All shape, aggregate work and byte checks precede arithmetic. Work charges stored matrix coefficients times vector count (including zeros); input byte budget charges the entire dense block; output budget must cover one widest-dimension block. Two scratch blocks, retained plan allocation and allocator overhead are additional costs and not fully charged. Direct final publication occurs only after all potential failure checks; a rejected lane leaves the entire output unchanged. Zero shortcuts follow right-to-left evaluation order. No raw buffer overlap, concurrent mutation or concurrent plan free; Python context manager retains the existing lifetime lock. There is no implicit fallback to arbitrary precision or sparse matrix-matrix chain execution.

Example, with a chain having three input coordinates:
```python
from array import array
with engine.prepare_csr_chain_i64([a_csr, b_csr]) as plan:
    # Vectors [1,2,3] and [4,5,6], interleaved by coordinate.
    y = plan.execute_batch(array("q", [1,4,2,5,3,6]), 2)
```
Return a flat array('q') with the output coordinates interleaved in the same way. Optional symbol absence raises NotImplementedError. Preparation still costs time and memory; no automatic batching of existing calls.

### Matched prepared-operand batch comparison

All twelve prior prepared chain configurations unchanged. Counts 4 and 16; deterministic independent vectors, with Python arbitrary-precision oracle for every lane. Fixture-specific absolute bounds ensure every intermediate int64 partial sum fits. Seven alternating timing batches per method and configuration, 30 calls per batch at widest dimension <=256, otherwise 10. Baseline: repeated single-vector prepared native calls, independent input and preallocated output vectors. Candidate: one native batch invocation, prepacked interleaved input and preallocated output block. SciPy: prepared int64 CSR matrices multiplied by a dense block (specialized sparse-dense multi-vector product), including returned-block allocation per stage. All evaluate identical right association and mathematical vectors. Input packing, plan preparation, SciPy operand construction and verification excluded from timing. Baseline outputs are separate arrays, candidate/SciPy interleaved blocks; no layout conversion is timed. Full public Python wrapper overhead not measured. Oracle checks after warmup and every timed batch.

Isolated native build from exact previous prepared-chain suffix 6bd57de00c4271e73fb47a2fc3446a02287d6a3d plus appended batch source 6fc669e6a474b0410db1954da29f701182b62173, minimal default-budget guard, GCC 14.2.0 -O3 C++17 with warnings as errors, Linux x86_64 AMD EPYC 9V74 with AVX-512F+DQ, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0; single-thread environment variables. Disassembly confirmed vpmullq instructions in the SIMD build. The 4-vector stage is scalar; both counts can use SIMD magnitude discovery. No claim for other CPU targets or batch sizes. Median microseconds per complete batch, not per vector.

| Case / density | Matrices | Vectors | Repeated single µs | Batch µs | SciPy block µs | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 64 / 1% | 8 | 4 | 6.620 | 5.165 | 24.528 | 1.28x |
| 64 / 1% | 8 | 16 | 25.454 | 4.298 | 27.493 | 5.92x |
| 64 / 10% | 4 | 4 | 8.122 | 4.137 | 19.804 | 1.96x |
| 64 / 10% | 4 | 16 | 37.216 | 4.574 | 30.321 | 8.14x |
| 256 / 1% | 4 | 4 | 13.857 | 11.261 | 22.077 | 1.23x |
| 256 / 1% | 4 | 16 | 55.175 | 8.488 | 46.057 | 6.50x |
| 256 / 5% | 4 | 4 | 31.980 | 20.282 | 52.930 | 1.58x |
| 256 / 5% | 4 | 16 | 127.814 | 22.716 | 149.565 | 5.63x |
| 512 / 1% | 8 | 4 | 60.197 | 51.641 | 103.669 | 1.17x |
| 512 / 1% | 8 | 16 | 240.083 | 41.421 | 271.559 | 5.80x |
| 1024 / 0.5% | 4 | 4 | 62.914 | 48.257 | 96.007 | 1.30x |
| 1024 / 0.5% | 4 | 16 | 251.897 | 58.519 | 290.847 | 4.30x |
| 2048 / 0% | 4 | 4 | 10.264 | 6.147 | 22.518 | 1.67x |
| 2048 / 0% | 4 | 16 | 41.641 | 21.134 | 34.190 | 1.97x |
| rectangular / 3% | 4 | 4 | 8.534 | 5.260 | 15.152 | 1.62x |
| rectangular / 3% | 4 | 16 | 32.358 | 5.061 | 23.623 | 6.39x |
| wide / 0.001% | 2 | 4 | 49.124 | 46.396 | 48.849 | 1.06x |
| wide / 0.001% | 2 | 16 | 208.036 | 140.856 | 125.226 | 1.48x |
| dense-row / 20% | 3 | 4 | 24.125 | 17.123 | 40.164 | 1.41x |
| dense-row / 20% | 3 | 16 | 96.308 | 15.772 | 113.339 | 6.11x |
| holdout-wide / 0.02% | 3 | 4 | 99.510 | 103.057 | 83.157 | 0.97x |
| holdout-wide / 0.02% | 3 | 16 | 376.094 | 112.928 | 276.348 | 3.33x |
| holdout-rect / 12% | 3 | 4 | 15.436 | 8.237 | 24.694 | 1.87x |
| holdout-rect / 12% | 3 | 16 | 60.041 | 7.319 | 57.926 | 8.20x |

Batch is faster than repeated prepared GTC calls on 23/24 comparisons and below same-run SciPy block medians on 22/24. All twelve 16-vector comparisons improved over repeated GTC; nonempty gains 1.48–8.20x. 256/5%, 16 vectors: 127.814 -> 22.716 µs, versus SciPy 149.565 µs. New rectangular 12%, 16 vectors: 60.041 -> 7.319 µs. 10000-wide/0.001%, 16 vectors: 208.036 -> 140.856 µs, still slower than SciPy 125.226 µs. 4096-wide/0.02%, 4 vectors: 99.510 -> 103.057 µs, a regression, and slower than SciPy 83.157 µs. The initial scalar block variant regressed on wide cases; tracking maxima during actual row computation reduced that overhead, then explicit runtime SIMD improved the 16-vector case. No universal acceleration or statistical superiority claim: prepared direct ctypes and SciPy allocate differently, shared-host noise, seven repetitions and synthetic fixtures limit generalization. No measured physical memory improvement. Hardware acceleration is conditional; portable timing is not claimed to match SIMD. No new untouched holdout. Do not multiply these ratios with earlier single-vector or preparation comparisons.

[Raw timing data](csr-chain-batch-ab.csv): 504 rows, Git blob 7b2318a1f11d1c3f24b596fe9a6e55b9a094966c. All timed batch results independently verified.

### Validation and reproduction

Isolated differential harness passed 500 seeded rectangular batch patterns with 12,575 exact vector oracle comparisons per build, including counts 1,3,4,8,16,17,128, zero lanes, malformed lengths/counts, insufficient work, INT64_MIN and late-stage overflow rejection with unchanged output. 320 concurrent batch calls sharing an immutable handle per build. Both runtime SIMD-enabled and forced-portable builds passed the same checks, and standalone ASan/UBSan smoke passed on both including exact output-byte boundaries. Added two full-project Python regression methods and direct native smoke. Local full checkout unavailable; full Python/native/Rust CI required, not inferred from isolated results. Native source and raw CSV transfer hashes verified.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_batch_ab.py build/native/libaxiom_gtc_native.so
python benchmarks/csr_chain_batch_validate.py build/native/libaxiom_gtc_native.so
```

For isolated reproduction use the existing csr_kernel_harness.py on the exact source revision; for forced-portable validation compile the extracted source with -DGTC_DISABLE_BATCH_SIMD and the same warning/optimization flags. Next: adaptive sparse intermediate blocks and compact dependency maps for wide cases, matched public Python timings (including packing/preparation), independent workloads and physical memory accounting. General sparse matrix-matrix chains, multicore scheduling and geometry-guided fusion remain research/engineering work.

## Compact intermediate dependencies and four-lane SIMD — 2026-12-15

Prior batch revision 62d051c889dbce03f6a0f08f8fd2df031b501d92 passed exact-head CI (49459547473). Tested prepared-chain source suffix Git blob be6e83606aae916fb132a077b70102e2b39c00ab (baseline), c94c8a6f6074b6fbafa2edb3d8f1a2f89531872e (candidate). Existing ABI 10 and public Python methods unchanged.

### Design and correctness

Preparation remaps each consuming stage's column indices if its producer has a compact nonempty-row representation. Store intermediate values in active-row order plus one shared zero slot for all structurally absent rows. The remap replaces existing indices in the owned snapshot; retained logical payload is unchanged. The temporary preparation map is full producer row width and is released before returning. Empty producers require no remap because execution exits at the zero stage. Every original coefficient still contributes to the same structural work count and certified bound. Even active rows not referenced by the following stage are evaluated and contribute to the maximum; cannot skip them and accidentally weaken conservative overflow rejection. Final output stays dense in original coordinate order. Both single and batched execution share the new internal mapping. Scratch width is the maximum required intermediate slot count, not the widest endpoint dimension; two alternating buffers still allocated for multistage nonzero input. Intermediate compact stages fill only their shared zero slot, not the dense absent rows. No shared mutable workspace. All original input/output logical byte ceilings and rejection/publication rules unchanged.

For count 4, runtime AVX-512F+DQ+VL enables 256-bit vpmullq across four int64 lanes. Existing 8/16-lane 512-bit paths use direct vector absolute magnitude and unsigned maximum; INT64_MIN magnitude remains 2^63 and is rejected before computation. Other CPUs/counts use existing portable code; -DGTC_DISABLE_BATCH_SIMD forces it. Exact stage bound certifies all signed products/partial sums before computation. No approximation, reassociation, implicit fallback, or unconditional ISA requirement. Output remains unchanged on rejected calls.

For the 10000-wide fixture the intermediate has 949 active rows: two 16-lane scratch buffers request 2*950*16*8 = 243,200 bytes instead of 2*10000*16*8 = 2,560,000 bytes (90.5% smaller). This is derived directly from the allocation size formula and deterministic fixture, not measured RSS, allocator overhead or total memory. Original logical retained payload unchanged; output and input remain dense. Preparation adds a remapping pass and temporary storage.

### Matched A/B

Same twelve fixtures as previous prepared batch benchmark, count 1 (single-vector native symbol), 4 and 16 (batch symbol). Old and new isolated shared libraries, each with its own immutable prepared handle. Prepacked inputs, preallocated caller outputs; identical right association, independent Python exact integer oracle and conservative int64 bounds. SciPy prepared int64 CSR matvec/block comparison includes its result allocation, excludes input packing/plan creation as do both GTC execution timings. Seven alternating execution batches per method/configuration; 100 calls per batch at widest dimension <=256, otherwise 30. Seven separate creation samples per library in fixed old-then-new order, free excluded. Exact oracle after warmup and every timed batch. GCC 14.2.0, -O3 C++17 warnings as errors, Linux x86_64 AMD EPYC 9V74, single-thread environment variables. Host supports AVX-512F+DQ+VL; disassembly verified 256-bit vpmullq. Isolated default-budget guard, not full Python API or full local repository integration. Timings are median microseconds per complete chain/block.

| Case / density | Vectors | Old GTC µs | New GTC µs | SciPy µs | Speedup |
|---|---:|---:|---:|---:|---:|
| 64 / 1% | 1 | 1.933 | 1.776 | 21.184 | 1.09x |
| 64 / 1% | 4 | 5.134 | 2.156 | 24.438 | 2.38x |
| 64 / 1% | 16 | 4.236 | 4.290 | 31.876 | 0.99x |
| 64 / 10% | 1 | 2.040 | 2.084 | 10.775 | 0.98x |
| 64 / 10% | 4 | 4.207 | 2.220 | 16.552 | 1.90x |
| 64 / 10% | 16 | 4.219 | 4.339 | 29.203 | 0.97x |
| 256 / 1% | 1 | 3.487 | 3.447 | 12.293 | 1.01x |
| 256 / 1% | 4 | 10.990 | 4.430 | 23.286 | 2.48x |
| 256 / 1% | 16 | 8.551 | 8.366 | 43.742 | 1.02x |
| 256 / 5% | 1 | 8.019 | 8.217 | 19.014 | 0.98x |
| 256 / 5% | 4 | 20.036 | 8.937 | 51.757 | 2.24x |
| 256 / 5% | 16 | 21.151 | 22.339 | 148.253 | 0.95x |
| 512 / 1% | 1 | 15.484 | 15.347 | 36.348 | 1.01x |
| 512 / 1% | 4 | 44.938 | 16.489 | 102.189 | 2.73x |
| 512 / 1% | 16 | 34.976 | 32.790 | 281.457 | 1.07x |
| 1024 / 0.5% | 1 | 16.380 | 16.287 | 27.686 | 1.01x |
| 1024 / 0.5% | 4 | 47.070 | 18.203 | 97.680 | 2.59x |
| 1024 / 0.5% | 16 | 42.623 | 43.680 | 271.049 | 0.98x |
| 2048 / 0% | 1 | 2.570 | 2.580 | 16.022 | 1.00x |
| 2048 / 0% | 4 | 5.805 | 5.771 | 20.421 | 1.01x |
| 2048 / 0% | 16 | 21.791 | 20.994 | 31.136 | 1.04x |
| rectangular / 3% | 1 | 2.100 | 2.015 | 10.997 | 1.04x |
| rectangular / 3% | 4 | 5.425 | 2.190 | 15.701 | 2.48x |
| rectangular / 3% | 16 | 4.245 | 4.454 | 22.914 | 0.95x |
| wide / 0.001% | 1 | 11.446 | 10.367 | 25.832 | 1.10x |
| wide / 0.001% | 4 | 49.799 | 35.339 | 52.177 | 1.41x |
| wide / 0.001% | 16 | 138.315 | 121.128 | 114.028 | 1.14x |
| dense-row / 20% | 1 | 6.692 | 7.360 | 16.625 | 0.91x |
| dense-row / 20% | 4 | 15.562 | 7.041 | 43.080 | 2.21x |
| dense-row / 20% | 16 | 15.889 | 15.748 | 117.531 | 1.01x |
| holdout-wide / 0.02% | 1 | 30.414 | 29.236 | 30.248 | 1.04x |
| holdout-wide / 0.02% | 4 | 102.651 | 33.792 | 70.746 | 3.04x |
| holdout-wide / 0.02% | 16 | 96.672 | 93.341 | 224.060 | 1.04x |
| holdout-rect / 12% | 1 | 3.478 | 3.525 | 10.234 | 0.99x |
| holdout-rect / 12% | 4 | 8.580 | 4.002 | 22.104 | 2.14x |
| holdout-rect / 12% | 16 | 7.237 | 7.164 | 55.276 | 1.01x |

All twelve four-vector medians lower (including a negligible empty-case difference), seven of twelve single-vector and seven of twelve 16-vector medians lower. Four-vector gains up to 3.04x (4096-wide 102.651 -> 33.792 µs, versus SciPy 70.746 µs). All twelve four-vector medians lower than SciPy; 35/36 across all counts, with 10000-wide/16 still slower (121.128 vs 114.028 µs). The earlier compact-only experiment had mixed results and is not the final candidate. Single-vector dense-row median regressed ~10%; 16-vector 256/5% ~6%; other small differences could reflect noise. Do not claim every workload improves or general superiority; seven batches, host variance, hardware conditions, differing output allocation and synthetic fixtures limit interpretation. No independent new holdout. No full public API, packing or physical memory benchmark. No cumulative multiplication of ratios.

| Case / density | Old preparation µs | New preparation µs |
|---|---:|---:|
| 64 / 1% | 10.025 | 4.948 |
| 64 / 10% | 9.504 | 8.693 |
| 256 / 1% | 15.793 | 15.022 |
| 256 / 5% | 62.283 | 56.604 |
| 512 / 1% | 112.428 | 106.840 |
| 1024 / 0.5% | 116.695 | 97.867 |
| 2048 / 0% | 22.043 | 21.673 |
| rectangular / 3% | 7.422 | 7.041 |
| wide / 0.001% | 100.610 | 92.869 |
| dense-row / 20% | 44.306 | 43.355 |
| holdout-wide / 0.02% | 83.776 | 92.388 |
| holdout-rect / 12% | 21.192 | 20.050 |

Creation timings are not alternating; do not infer a general preparation improvement. Wide fixture remapping costs depend on active rows, consuming columns and host. Raw [final data](csr-chain-compact-simd-ab.csv) 924 rows (756 execution batches, 168 creation measurements), SHA dc21be5cd2c65294e265bc6bacdc76fb508b7afc; [compact-only experiment](csr-chain-compact-only-ab.csv) 924 rows, SHA 298421a145560c1fb18a634993b7c3a45dd71979.

### Validation and reproduction

Both SIMD and forced-portable isolated release builds passed existing 500 batch patterns/12,575 exact vector oracle comparisons and 320 concurrent batch calls per build, plus 500 single-vector patterns/2,000 ownership and changing-vector exact comparisons and 320 concurrent single-vector calls per build. Targeted isolated ASan/UBSan tests passed on both builds: compact producer/consumer remapping of present and absent rows, counts 1/4/8/16/17/128, exact logical output-byte boundaries, original retained payload, and rejection for an overflowing bound contributed by an unreferenced active row. Existing batch sanitizer smoke rerun on SIMD build. Added Python integration regression for remapping and preservation of conservative rejection. Full local checkout unavailable; complete remote CI required. Source and raw data Git blob hashes verified.

```bash
git show 62d051c889dbce03f6a0f08f8fd2df031b501d92:native/src/gtc.cpp > /tmp/old.cpp
git show HEAD:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_compact_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_batch_validate.py /tmp/new.so
python benchmarks/csr_chain_plan_validate.py /tmp/new.so
```

Next: improve wide input/output bandwidth and portable SIMD, measured public Python API and packing overhead, independent larger cases, complete allocator accounting, general matrix-matrix chains. Do not introduce global caches or relaxed bounds to chase timing.

## Fixed-coordinate projected chain endpoints — 2026-12-15

Source commit 7b58671a89c46e6c7866a90a114054a4a357bc29. Prior compact intermediate/four-lane SIMD exact-head CI passed on c996125 (49460755292). Three optional additive ABI-10 symbols: gtc_csr_chain_projected_create, gtc_csr_chain_projected_coordinates, gtc_csr_chain_projected_execute. Python NativeEngine.prepare_projected_csr_chain_i64 returns an owned plan with input_coordinates and output_coordinates. Existing dense plan methods retain dense input/output semantics; handles are mode-checked.

### Representation and contract

A projected plan is an opt-in fixed coordinate layout, not arbitrary sparse input or a general sparse matrix-matrix chain. The rightmost stage's distinct referenced input columns become sorted packed coordinates; remap its indices to these slots. Omitted input coordinates are **defined as zero**. All supplied coefficients, including zeros, are independently validated. The leftmost stage returns its structural active rows if compact, all rows if noncompact, or no rows if empty. Structural output can contain numeric zeros. No rows are removed based on numerical cancellation. Reconstruct the original dense output by scattering returned rows into a zero-filled full array if required. The plan retains the original shape and immutable matrix snapshot. The additional input coordinate map is included in reported logical retained payload, but temporary remapping arrays, vector capacities, object metadata, Python coordinate copies and allocator overhead are not fully counted.

Preparation charges original matrix CSR bytes and work. Coordinate query copies charge uint32 output bytes and publish only after capacity/budget checks. Execution charges packed input bytes and max(output row count, compact intermediate scratch slots)*lanes*8 logical output bytes. Two scratch blocks and retained allocation are additional. Original coefficient count times lanes still charges work, and every arithmetic stage uses the existing conservative exact bound with the packed vector interpreted as the zero-extended dense input. No pruning of unreferenced intermediate active rows, and empty final support cannot hide a prior right-stage overflow. Entire batch transactional; no concurrent handle free, no aliased or mutated buffers. Dense handles are rejected by projected execute/query and projected handles by dense single/batch execution. Both zero-length endpoints may use null buffers. Runtime SIMD and portable fallback remain available; no unconditional CPU instruction requirement. No approximate arithmetic, implicit fallback or automatic projection of arbitrary dense input.

Example (last matrix uses input coordinates 4 and 19):
```python
from array import array
with engine.prepare_projected_csr_chain_i64([a_csr, b_csr]) as plan:
    print(tuple(plan.input_coordinates), tuple(plan.output_coordinates))
    # Two vectors, packed by original coordinate in plan.input_coordinates.
    result = plan.execute_batch(array("q", [2,3,1,2]), 2)
```
For a normal dense plan the coordinate properties are ranges over the original dimensions. Projected execute() is count-one batch execution. Do not pass full dense inputs to a projected plan unless the coordinate layout is actually full.

### Matched prepared API comparison

Seven deterministic cases, including new wide rectangular and 100000-wide configurations, two lane counts (4 and 16), seven alternating execution batches per method/configuration, 30 invocations per batch at widest dimension <=4096, otherwise 10. Baseline old dense plan (exact suffix c94c8a6f6074b6fbafa2edb3d8f1a2f89531872e), candidate dense and projected modes (exact suffix 8e6eb8014cf4355135bbcfdc7827f75a9f01b67a), and SciPy prepared int64 CSR block multiplication. Dense inputs contain exactly the same supplied values with zeros in omitted coordinates; dense results checked in full against Python arbitrary-precision integer oracle, projected results checked on returned coordinates and structural omitted rows are known zero. Fixture conservative absolute bounds independently ensure int64 partial sums fit. GTC input/output arrays and descriptors preallocated; SciPy allocates its dense results. Input packing, coordinate queries, dense reconstruction, plan creation/destruction and full Python wrapper overhead excluded from execution timing. Therefore this measures a change in endpoint representation, not a general dense-output speedup; dense-output baseline has a different result layout. Seven creation measurements per method, excluding free and coordinate export.

Isolated GCC C++17 -O3 release builds with identical default-budget guard, warnings as errors, Linux x86_64, runtime SIMD-enabled. Full checkout unavailable locally. Median microseconds per complete batch.

| Case / density | Vectors | Packed input/full | Packed output/full | Old dense µs | New dense µs | Projected µs | SciPy dense µs | Old/projected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wide / 0.001% | 4 | 951/10000 | 950/10000 | 27.269 | 29.224 | 6.322 | 42.153 | 4.31x |
| wide / 0.001% | 16 | 951/10000 | 950/10000 | 107.249 | 108.527 | 16.464 | 177.504 | 6.51x |
| wide4096 / 0.02% | 4 | 2266/4096 | 4096/4096 | 37.759 | 34.638 | 26.614 | 71.953 | 1.42x |
| wide4096 / 0.02% | 16 | 2266/4096 | 4096/4096 | 95.822 | 98.996 | 82.423 | 240.631 | 1.16x |
| rectangular-wide / 0.0005% | 4 | 150/30000 | 100/20000 | 73.535 | 72.293 | 2.296 | 31.310 | 32.02x |
| rectangular-wide / 0.0005% | 16 | 150/30000 | 100/20000 | 275.439 | 288.727 | 5.542 | 123.719 | 49.70x |
| wide100k / 1e-05% | 4 | 997/100000 | 992/100000 | 266.475 | 270.946 | 7.061 | 303.843 | 37.74x |
| wide100k / 1e-05% | 16 | 997/100000 | 992/100000 | 1214.775 | 1243.444 | 21.806 | 1432.402 | 55.71x |
| small / 1% | 4 | 33/64 | 64/64 | 1.691 | 1.724 | 1.703 | 12.525 | 0.99x |
| small / 1% | 16 | 33/64 | 64/64 | 2.808 | 2.816 | 2.560 | 17.540 | 1.10x |
| dense-row / 20% | 4 | 128/128 | 128/128 | 7.094 | 6.180 | 6.338 | 38.863 | 1.12x |
| dense-row / 20% | 16 | 128/128 | 128/128 | 14.598 | 11.244 | 11.924 | 112.464 | 1.22x |
| empty / 0% | 4 | 0/2048 | 0/2048 | 5.694 | 5.761 | 1.106 | 9.635 | 5.15x |
| empty / 0% | 16 | 0/2048 | 0/2048 | 20.168 | 20.628 | 1.100 | 15.662 | 18.34x |

Projected medians improve over old dense on 13/14 cases and are below same-run SciPy dense medians on 14/14. The 100000-wide/16 case uses 997/100000 input coordinates and 992/100000 output rows (about 99% fewer endpoint elements), 1214.775 -> 21.806 µs (55.71x), SciPy dense 1432.402 µs. Wide rectangular/16: 275.439 -> 5.542 µs (49.70x). These gains assume already packed inputs and compact output is useful to the caller. Small and dense cases have limited benefit; small/4 slightly regressed, and ordinary dense mode results are mixed. No general acceleration or statistically rigorous superiority claim; single host, seven repeats, different representation and allocation contracts. No independent external holdout or physical allocation measurement.

| Case | Old preparation µs | New dense preparation µs | Projected preparation µs |
|---|---:|---:|---:|
| wide | 101.412 | 103.705 | 110.686 |
| wide4096 | 84.737 | 94.853 | 217.246 |
| rectangular-wide | 73.621 | 80.121 | 81.863 |
| wide100k | 791.929 | 774.142 | 777.206 |
| small | 3.365 | 3.365 | 3.725 |
| dense-row | 41.482 | 44.216 | 75.783 |
| empty | 12.058 | 11.778 | 11.937 |

Raw [benchmark CSV](csr-chain-projected-ab.csv): 539 records, Git blob b2f4690a59bca345efd8acfcdb86dada4bfc777e. Preparation samples exclude coordinate export; no end-to-end break-even claim.

### Verification

500 seeded projected rectangular patterns, 12,575 exact vector comparisons per SIMD-enabled and forced-portable build; 320 concurrent transactional calls per build, including late overflow, INT64_MIN, work limits, immutable source ownership, wrong-mode rejection, and empty output. Existing dense batch suite (12,575 comparisons and 320 concurrent calls) and dense single plan suite (2,000 comparisons and 320 concurrent calls) rerun on candidate SIMD build, passed. Targeted isolated ASan/UBSan tests passed on both builds, including coordinate capacity/byte boundaries, exact packed execution byte boundary, null empty endpoints and unchanged outputs. Added full Python integration regressions. Local native source and benchmark blobs verified; full repository integration CI and wrapper validation pending at publication.

```bash
git show c9961258516630ccac8661abdcc57fd18640ddc8:native/src/gtc.cpp > /tmp/old.cpp
git show 7b58671a89c46e6c7866a90a114054a4a357bc29:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_projected_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_projected_validate.py /tmp/new.so
```

Next measure the full public Python path, coordinate packing/reconstruction, physical allocation and independent workloads. Arbitrary sparse endpoint supports, general sparse matrix-matrix chains, multicore scheduling and geometry-guided fusion remain open.

## Certified structural zero propagation — 2026-12-15

Source commit 50a38c5f021dccf6f179f4a70cbffb6384381edd. Prior projected endpoint exact-head CI passed on bedc8f6 (49462161319). No public API or ABI change. Opt-in projected plans now propagate structural support right-to-left during creation. A product whose input coordinate is provably zero for every packed input may be removed; a row without surviving terms is provably zero. Compact intermediate slots and remap consuming columns accordingly. Preserve original coefficient maxima, maximum row widths, work accounting, evaluation order, endpoint coordinate lists, and all-stage conservative overflow checks, including original large coefficients multiplying structural zeros. All potentially nonzero intermediate rows are still evaluated, whether used by the next stage or not. A final-stage live-row index is added only when at most a quarter of its original stored rows remain live and the index fits within logical payload savings. Final output is zero-filled in the original coordinate order before evaluating those rows. Dense mode retains original semantics; its performance was not remeasured. Logical scratch/output budget follows compact intermediate slot count, and may be smaller than before. Vector capacities, temporary remapping arrays and allocator overhead are not fully counted; reduced logical retained lengths do not prove reduced retained physical allocation.

For structural support S_j at the input of matrix A_j, a row is potentially nonzero iff it contains a nonzero coefficient at a column in S_j. Induction proves every removed product is zero. This does not predict numerical cancellation. Original conservative arithmetic and work certification remain deliberately stronger than necessary after pruning; no reassociation or change to accepted arithmetic bounds.

### Same-layout projected A/B

Seven previous projected fixtures plus two deeper diagnostics, deep-wide = four 10000x10000 matrices at 0.002%, deep-medium = four 2048x2048 matrices at 0.03%. Both old and new projected plans return identical coordinate maps and packed outputs for identical inputs. Seven alternating execution batches per method/configuration, 30 invocations per batch at widest dimension <=4096, otherwise 10. Native preallocated buffers, independent Python exact integer oracle after warmup and each timed batch; conservative fixture bounds ensure no overflow. Creation samples seven per method, fixed old-then-new order, free excluded. No new SciPy comparison; unlike the previous dense/projected comparison, this A/B holds endpoint layout constant. Packing, Python wrapper, coordinate export and reconstruction excluded. Isolated GCC 14.2.0 C++17 -O3 builds, warnings as errors, same default-budget guard, x86-64 AVX-512-capable host, single-thread environment variables. Old suffix blob 8e6eb8014cf4355135bbcfdc7827f75a9f01b67a; final candidate 22c036dc674eca1b5f40e9b262216549b946da87.

| Case / density | Vectors | Old projected µs | Pruned projected µs | Gain |
|---|---:|---:|---:|---:|
| wide / 0.001% | 4 | 5.890 | 5.342 | 1.10x |
| wide / 0.001% | 16 | 15.350 | 14.729 | 1.04x |
| wide4096 / 0.02% | 4 | 28.170 | 34.767 | 0.81x |
| wide4096 / 0.02% | 16 | 81.528 | 77.465 | 1.05x |
| rectangular-wide / 0.0005% | 4 | 1.930 | 1.879 | 1.03x |
| rectangular-wide / 0.0005% | 16 | 3.393 | 3.341 | 1.02x |
| wide100k / 1e-05% | 4 | 6.077 | 5.369 | 1.13x |
| wide100k / 1e-05% | 16 | 16.544 | 15.266 | 1.08x |
| small / 1% | 4 | 1.646 | 1.571 | 1.05x |
| small / 1% | 16 | 2.503 | 2.261 | 1.11x |
| dense-row / 20% | 4 | 5.872 | 5.931 | 0.99x |
| dense-row / 20% | 16 | 14.524 | 13.994 | 1.04x |
| empty / 0% | 4 | 1.062 | 1.066 | 1.00x |
| empty / 0% | 16 | 1.049 | 1.055 | 0.99x |
| deep-wide / 0.002% | 4 | 17.851 | 10.003 | 1.78x |
| deep-wide / 0.002% | 16 | 50.109 | 29.116 | 1.72x |
| deep-medium / 0.03% | 4 | 17.546 | 13.909 | 1.26x |
| deep-medium / 0.03% | 16 | 53.021 | 34.993 | 1.52x |

14/18 medians lower. Deep-wide four-vector 17.851 -> 10.003 µs (1.78x), sixteen-vector 50.109 -> 29.116 µs (1.72x). Exact structural counts on deep-wide: 8000 original terms, 2466 retained (69.175% fewer arithmetic terms per vector); deep-medium 5032 -> 2271. Original structural work charge unchanged. Wide4096/4 regresses 28.170 -> 34.767 µs (23.4% longer); dense-row/4 and empty cases slightly regress. Preparation adds work and may outweigh gains for few calls. Earlier prune-only and compact-row experiments showed mixed results; final candidate adds bounded live-output-row index. No universal acceleration or new external baseline claim. New deeper diagnostics were used to evaluate variants, not independent final holdouts. Seven repetitions and shared-host variation limit generalization.

| Case | Old prepare µs | New prepare µs |
|---|---:|---:|
| wide | 112.428 | 110.035 |
| wide4096 | 200.780 | 342.312 |
| rectangular-wide | 85.397 | 70.836 |
| wide100k | 794.558 | 681.409 |
| small | 3.716 | 4.617 |
| dense-row | 83.205 | 87.420 |
| empty | 13.571 | 10.856 |
| deep-wide | 341.601 | 377.895 |
| deep-medium | 66.470 | 126.028 |

Raw [final measurements](csr-chain-zero-prune-ab.csv): 378 records, 252 oracle-verified execution batches and 126 creation measurements. Blob 4f54e365fe492838ae4c12feda1a7009deecc82f. Earlier experiments retained as separate raw CSVs where available. No full public API or physical memory benchmark.

### Verification

Both SIMD and forced-portable isolated release builds passed projected differential suite: 500 seeded patterns and 12,575 exact vector comparisons per build, 320 concurrent transactional calls per build. Candidate SIMD also passed existing dense batch 12,575 comparisons/320 concurrent calls and dense single-plan 2,000 comparisons/320 concurrent calls. Targeted isolated ASan/UBSan tests passed on both builds, including structural-zero coefficient overflow rejection, original work charge, propagation across three matrices and unchanged output on failure. Two Python integration methods committed. Full repository integration CI required; no claimed full local-suite count. Exact source and benchmark transfer hashes checked.

```bash
git show bedc8f6c2218570705bde006b0faf2b0c64894a1:native/src/gtc.cpp > /tmp/old.cpp
git show 50a38c5f021dccf6f179f4a70cbffb6384381edd:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_zero_prune_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_projected_validate.py /tmp/new.so
```

Next measure public Python end-to-end including preparation/packing and independent cases, address wide4096 regression and physical allocation accounting before claiming broader performance. General sparse matrix-matrix chains, adaptive arbitrary sparse inputs, multicore scheduling and geometry-guided fusion remain open.

## Adaptive pruning preparation and wider batch SIMD — 2026-12-15

Source commit c52240b909d2958ce865644c85ef8dca3536253d. Prior zero-pruning exact-head CI passed on 09cd7b4 (49463110010). No ABI or public interface change.

### Implementation

- Cache the exact conservative maximum admissible input magnitude for each nonempty stage: floor(floor(INT64_MAX / original_max_row_width) / original_max_coefficient). This is equivalent to the prior product bound, including the zero-input case and cases in which the bound is zero. Retain the original coefficient/row maxima, work accounting, evaluation order, and all-lane transactional publication.
- Merge row validation and structural statistics discovery; adapt sparse offset validation to row density, certify monotone endpoints before indexing any column, and aggregate coefficient zero/unsigned magnitude validation. Empty rows still validated. No unchecked or weakened validation.
- For projected mode remap original consumer columns directly during right-to-left pruning instead of a redundant compact remap followed by a pruning remap. For the last consuming stage only, if its producer stays noncompact and at least 7/8 of rows remain live (integer threshold nr-floor(nr/8)), retaining structural zero terms avoids a pruning pass without changing intermediate scratch width. All such terms evaluate exactly to zero. Increase the final live-row indexing threshold from one-quarter to one-half of stored rows, still subject to the original logical-payload savings test. Selection is heuristic, not a universal crossover proof.
- Use direct marking and sorted coordinate enumeration when input dimension <=8 times the last-stage stored coefficient count; otherwise sort and deduplicate. Skip projection map allocation for empty input support. Endpoint layouts unchanged.
- Dispatch 32-, 64-, and 128-lane batches to the existing AVX-512F+DQ template (four, eight, or sixteen 512-bit lane groups). Other counts keep existing dispatch/fallback. Runtime capability guard and GTC_DISABLE_BATCH_SIMD unchanged. No general SIMD claim for arbitrary lane counts or other processor architectures.
- Dense plans share improved validation and cached stage bounds; full dense performance has not been remeasured. Logical budgets remain as previously documented; retained capacities, scratch and temporary preparation allocations not fully charged.

### Matched projected A/B

Same nine previous fixtures, plus two diagnostic configurations selected and tested after final candidate selection: new-wide-rect [3072,6144,1024,4096] at 0.008% and new-medium-deep six 320x320 matrices at 0.9%. No subsequent tuning on these two results; not an external independent benchmark. Batch counts 4,16,32,64,128. Seven alternating execution batches and seven alternating creation measurements per method/case; creation excludes free and coordinate export. 30 invocations per batch at widest dimension <=4096, otherwise 10. Inputs prepacked and caller outputs preallocated, identical projected layouts verified. Independent Python integer oracle verified at warmup and after each timed batch; conservative fixture bounds ensure intermediate int64 values fit. No new SciPy comparison; no packing, reconstruction, full Python wrapper or physical memory benchmark. Isolated GCC C++17 -O3 warnings-as-errors release libraries with common default-budget guard on Linux x86_64 AMD EPYC 9V74, single-thread environment variables. Baseline suffix 22c036dc674eca1b5f40e9b262216549b946da87; candidate e73e5e6b6240a1bc8188e3949860b044bed76ebd.

| Case / density | Vectors | Old projected µs | New projected µs | Speedup |
|---|---:|---:|---:|---:|
| wide / 0.001% | 4 | 5.369 | 5.530 | 0.97x |
| wide / 0.001% | 16 | 14.716 | 16.349 | 0.90x |
| wide / 0.001% | 32 | 60.013 | 26.093 | 2.30x |
| wide / 0.001% | 64 | 135.490 | 60.017 | 2.26x |
| wide / 0.001% | 128 | 243.876 | 119.630 | 2.04x |
| wide4096 / 0.02% | 4 | 39.412 | 31.796 | 1.24x |
| wide4096 / 0.02% | 16 | 79.673 | 79.997 | 1.00x |
| wide4096 / 0.02% | 32 | 489.937 | 135.308 | 3.62x |
| wide4096 / 0.02% | 64 | 834.626 | 234.370 | 3.56x |
| wide4096 / 0.02% | 128 | 1716.889 | 505.958 | 3.39x |
| rectangular-wide / 0.0005% | 4 | 1.873 | 1.877 | 1.00x |
| rectangular-wide / 0.0005% | 16 | 3.314 | 3.291 | 1.01x |
| rectangular-wide / 0.0005% | 32 | 9.461 | 5.000 | 1.89x |
| rectangular-wide / 0.0005% | 64 | 20.519 | 8.103 | 2.53x |
| rectangular-wide / 0.0005% | 128 | 36.544 | 18.754 | 1.95x |
| wide100k / 1e-05% | 4 | 5.333 | 5.301 | 1.01x |
| wide100k / 1e-05% | 16 | 16.483 | 14.931 | 1.10x |
| wide100k / 1e-05% | 32 | 59.730 | 36.681 | 1.63x |
| wide100k / 1e-05% | 64 | 136.959 | 55.644 | 2.46x |
| wide100k / 1e-05% | 128 | 230.775 | 107.302 | 2.15x |
| small / 1% | 4 | 1.580 | 1.573 | 1.00x |
| small / 1% | 16 | 2.279 | 2.291 | 0.99x |
| small / 1% | 32 | 6.272 | 2.836 | 2.21x |
| small / 1% | 64 | 11.494 | 4.016 | 2.86x |
| small / 1% | 128 | 21.526 | 7.446 | 2.89x |
| dense-row / 20% | 4 | 6.146 | 6.137 | 1.00x |
| dense-row / 20% | 16 | 13.682 | 13.258 | 1.03x |
| dense-row / 20% | 32 | 140.198 | 20.184 | 6.95x |
| dense-row / 20% | 64 | 267.127 | 54.131 | 4.93x |
| dense-row / 20% | 128 | 539.246 | 122.678 | 4.40x |
| empty / 0% | 4 | 1.087 | 1.072 | 1.01x |
| empty / 0% | 16 | 1.083 | 1.076 | 1.01x |
| empty / 0% | 32 | 1.074 | 1.061 | 1.01x |
| empty / 0% | 64 | 1.084 | 1.061 | 1.02x |
| empty / 0% | 128 | 1.075 | 1.069 | 1.01x |
| deep-wide / 0.002% | 4 | 10.601 | 10.269 | 1.03x |
| deep-wide / 0.002% | 16 | 29.844 | 29.062 | 1.03x |
| deep-wide / 0.002% | 32 | 141.594 | 56.855 | 2.49x |
| deep-wide / 0.002% | 64 | 254.121 | 109.708 | 2.32x |
| deep-wide / 0.002% | 128 | 509.113 | 213.713 | 2.38x |
| deep-medium / 0.03% | 4 | 14.859 | 12.496 | 1.19x |
| deep-medium / 0.03% | 16 | 36.832 | 34.167 | 1.08x |
| deep-medium / 0.03% | 32 | 189.179 | 53.741 | 3.52x |
| deep-medium / 0.03% | 64 | 346.188 | 94.465 | 3.66x |
| deep-medium / 0.03% | 128 | 657.059 | 189.995 | 3.46x |
| new-wide-rect / 0.008% | 4 | 5.041 | 4.966 | 1.01x |
| new-wide-rect / 0.008% | 16 | 13.265 | 13.319 | 1.00x |
| new-wide-rect / 0.008% | 32 | 54.526 | 22.889 | 2.38x |
| new-wide-rect / 0.008% | 64 | 101.250 | 39.462 | 2.57x |
| new-wide-rect / 0.008% | 128 | 208.439 | 83.765 | 2.49x |
| new-medium-deep / 0.9% | 4 | 7.400 | 7.653 | 0.97x |
| new-medium-deep / 0.9% | 16 | 15.294 | 15.093 | 1.01x |
| new-medium-deep / 0.9% | 32 | 124.142 | 21.729 | 5.71x |
| new-medium-deep / 0.9% | 64 | 236.339 | 53.324 | 4.43x |
| new-medium-deep / 0.9% | 128 | 444.169 | 97.040 | 4.58x |

48/55 execution medians improved, all 30 nonempty 32/64/128-lane comparisons improved. Maximum 6.95x on dense-row/32 (140.198 -> 20.184 µs); 4096/4 (39.412 -> 31.796 µs, 19.32% lower) and 4096/16 (79.673 -> 79.997 µs, 0.41% higher). This is evidence against the immediately preceding pruned kernel, not proof of recovery relative to the pre-prune revision. Small/16, wide/4 and /16, rectangular-wide/4, new-wide-rect/16 and new-medium-deep/4 have slower medians; some differences are negligible, others not. Shared-host noise, seven repetitions and hardware-specific speed gains preclude universal performance claims. Earlier variants were measured and superseded; raw data retained below. Do not combine gains across earlier benchmarks.

| Case | Old preparation µs | New preparation µs | Speedup |
|---|---:|---:|---:|
| wide | 122.745 | 100.050 | 1.23x |
| wide4096 | 359.681 | 228.493 | 1.57x |
| rectangular-wide | 70.255 | 43.555 | 1.61x |
| wide100k | 733.031 | 718.129 | 1.02x |
| small | 4.537 | 3.906 | 1.16x |
| dense-row | 89.535 | 21.071 | 4.25x |
| empty | 10.916 | 2.664 | 4.10x |
| deep-wide | 423.636 | 274.493 | 1.54x |
| deep-medium | 157.266 | 106.701 | 1.47x |
| new-wide-rect | 69.654 | 65.338 | 1.07x |
| new-medium-deep | 58.357 | 29.325 | 1.99x |

All eleven preparation medians lower. Dense-row 89.535 -> 21.071 µs (~4.25x). Empty preparation 10.916 -> 2.664 µs (~4.10x); empty case is not representative of nonempty arithmetic.

Raw [final measurements](csr-chain-adaptive-prune-ab.csv): 924 records (770 execution batches, 154 creation samples), blob 1c110d6da292b8fe439a1b45a86a9bf56a19ce20. Earlier variants: [initial](csr-chain-adaptive-prune-initial.csv), [wider SIMD, quarter threshold](csr-chain-adaptive-prune-simd-experiment.csv), [half threshold diagnostic](csr-chain-adaptive-prune-threshold-experiment.csv).

### Verification and reproduction

Isolated SIMD and forced-portable release builds passed expanded 500-pattern projected validation (15,047 exact vector comparisons and 320 concurrent transactional calls per build, including new 32/64 counts), existing dense batch suite (12,575 exact comparisons and 320 concurrent calls per build), and dense single plan suite (2,000 exact comparisons and 320 concurrent calls per build). Targeted ASan/UBSan tests passed on both builds for malformed sparse offsets and columns, 32/64/128-lane arithmetic and byte boundaries, retained structural-zero coefficient overflow and unchanged output. Prior zero-pruning sanitizer smoke rerun on SIMD build. New Python integration methods committed; full local checkout unavailable, full exact-head CI required. Source and raw benchmark Git blob hashes verified. No local full-suite count, no new physical allocation result.

```bash
git show 09cd7b463a6985c8bbceb331bceb9a7838f3209d:native/src/gtc.cpp > /tmp/old.cpp
git show c52240b909d2958ce865644c85ef8dca3536253d:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_adaptive_prune_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_adaptive_prune_validate.py /tmp/new.so
```

Next measure public Python API including preparation/packing, retained physical allocation, direct pre-prune A/B for wide4096, independent competitive cases, arbitrary-count SIMD and portable performance. General sparse matrix-matrix chains, multicore execution and geometry-guided fusion remain open.

## Certified compact int32 SIMD working storage — 2026-12-15

Source commit 631d3753c4a42652a5c7931d4e750e7355f904ba. Prior adaptive-pruning exact-head CI passed on 3c87266 (49464319734). ABI 10 and public interfaces unchanged. Existing int64 SIMD/portable paths remain.

### Arithmetic and storage proof

After all original shape, work, byte and input-magnitude checks, consider compact arithmetic only for SIMD-capable x86-64, 32/64/128 lanes, original stored work >=512 and >=3 times the packed input row count (dense mode: full input width). This is an empirical compute-intensity heuristic, not a proven crossover. Propagate a whole-chain conservative bound from the actual maximum absolute input using each ORIGINAL row width and coefficient maximum. At each nonzero stage require the current bound <= floor(floor(INT32_MAX / original_max_row_width) / original_max_coefficient), then multiply by those original maxima. A structurally empty stage ends the proof as it ends original evaluation. All accepted products and partial sums fit in [-INT32_MAX,INT32_MAX], so the original stage int64 certificate is necessarily satisfied. If proof fails, execute the existing int64 path with its per-stage actual magnitude checks: do not reject a valid int64 workload based on the stronger i32 sufficient condition. This also handles cancellation and INT32_MIN or larger inputs that are valid int64. Initial INT64_MIN rejection and original work charge unchanged. Retain all original output layout and structural pruning semantics; no reassociation or approximate arithmetic.

The certified path packs each input int64 to int32 once, stores two int32 scratch blocks, uses 16 arithmetic lanes per 512-bit register, and widens final results exactly to int64. Every intermediate element read is first initialized by the preceding stage (including shared zero slots). All allocations precede publication; after proof there is no arithmetic rejection path. No repeated intermediate magnitude scans needed on this path. Original logical input/output byte limits stay unchanged. Scratch requests use input_length*4 + 2*scratch_width*lanes*4 bytes versus the prior 2*scratch_width*lanes*8 bytes; the internal intermediate buffers are half size but the packed input allocation is extra, so total requested working storage is not always smaller. For equal input and scratch width of 128 and 128 lanes, this is 196608 vs 262144 requested bytes (25% less), excluding retained snapshots, external input/output and allocator overhead. No measured RSS claim. No new unconditional ISA requirement or parallel runtime dependency.

### Matched projected-to-projected A/B

Same eleven fixtures as adaptive-prune study, 4/16/32/64/128 vectors, identical projected maps, independent exact Python integer oracle after warmup and every timed batch, preallocated caller outputs, seven alternating execution batches and seven alternating preparation measurements per method/case. 30 invocations per batch at widest dimension <=4096, otherwise 10. Timing excludes preparation, input packing at application boundary, coordinate export, reconstruction and full Python wrapper overhead; candidate's internal packing IS included. Same extracted prefix/default-budget guard and GCC C++17 -O3 warnings-as-errors build on AMD EPYC 9V74, five visible CPUs, CPU quota four cores, AVX-512F/DQ, single-thread environment variables. Baseline suffix e73e5e6b6240a1bc8188e3949860b044bed76ebd and final candidate 202a0103b2dd8252f406d3d406b96c06a0b70783 Git blobs verified. No new independent fixture or SciPy comparison; isolated native rather than full checkout. All values in microseconds per complete batch.

| Case / density | Vectors | Previous | Compact candidate | Speedup |
|---|---:|---:|---:|---:|
| wide / 0.001% | 32 | 35.235 | 34.611 | 1.02x |
| wide / 0.001% | 64 | 60.175 | 59.523 | 1.01x |
| wide / 0.001% | 128 | 129.319 | 134.295 | 0.96x |
| wide4096 / 0.02% | 32 | 161.571 | 145.810 | 1.11x |
| wide4096 / 0.02% | 64 | 269.431 | 210.347 | 1.28x |
| wide4096 / 0.02% | 128 | 585.143 | 484.200 | 1.21x |
| rectangular-wide / 0.0005% | 32 | 4.953 | 4.953 | 1.00x |
| rectangular-wide / 0.0005% | 64 | 8.752 | 8.297 | 1.05x |
| rectangular-wide / 0.0005% | 128 | 15.385 | 15.259 | 1.01x |
| wide100k / 1e-05% | 32 | 30.093 | 30.069 | 1.00x |
| wide100k / 1e-05% | 64 | 67.105 | 57.082 | 1.18x |
| wide100k / 1e-05% | 128 | 128.399 | 137.975 | 0.93x |
| small / 1% | 32 | 4.026 | 2.860 | 1.41x |
| small / 1% | 64 | 4.092 | 4.098 | 1.00x |
| small / 1% | 128 | 8.242 | 6.953 | 1.19x |
| dense-row / 20% | 32 | 23.169 | 13.705 | 1.69x |
| dense-row / 20% | 64 | 66.470 | 35.498 | 1.87x |
| dense-row / 20% | 128 | 125.803 | 60.604 | 2.08x |
| empty / 0% | 32 | 1.076 | 1.090 | 0.99x |
| empty / 0% | 64 | 1.073 | 1.079 | 0.99x |
| empty / 0% | 128 | 1.098 | 1.114 | 0.99x |
| deep-wide / 0.002% | 32 | 68.552 | 67.485 | 1.02x |
| deep-wide / 0.002% | 64 | 112.745 | 107.504 | 1.05x |
| deep-wide / 0.002% | 128 | 229.649 | 220.690 | 1.04x |
| deep-medium / 0.03% | 32 | 57.900 | 45.417 | 1.27x |
| deep-medium / 0.03% | 64 | 113.264 | 94.381 | 1.20x |
| deep-medium / 0.03% | 128 | 231.278 | 167.197 | 1.38x |
| new-wide-rect / 0.008% | 32 | 23.586 | 20.116 | 1.17x |
| new-wide-rect / 0.008% | 64 | 45.105 | 39.703 | 1.14x |
| new-wide-rect / 0.008% | 128 | 100.668 | 80.728 | 1.25x |
| new-medium-deep / 0.9% | 32 | 25.511 | 17.953 | 1.42x |
| new-medium-deep / 0.9% | 64 | 49.728 | 35.568 | 1.40x |
| new-medium-deep / 0.9% | 128 | 119.197 | 76.663 | 1.55x |

42/55 total medians lower, 26/30 nonempty large-batch medians lower. Dense-row/128: 125.803 -> 60.604 us (2.08x), /64: 66.470 -> 35.498 us (1.87x); wide4096/128 585.143 -> 484.200 us (1.21x), deep-medium/128 231.278 -> 167.197 us (1.38x), new-medium-deep/128 119.197 -> 76.663 us (1.55x). Wide100k/128 128.399 -> 137.975 us (~7.5% slower), even though this fixture does not select compact arithmetic under the final heuristic; host variation and code placement may contribute. Do not attribute timing differences in unchanged small-batch or preparation code to the new arithmetic path. Six of eleven preparation medians lower, but creation code unchanged. No general acceleration or statistically rigorous superiority claim; seven batches and host variation limit inference. Dense endpoint execution correctness tested, performance not measured.

Rejected experiments: interleaved 32-bit modular arithmetic with 64-bit storage offered small inconsistent gains; unconditional compact-storage selection for original work >=512 hurt very sparse wide cases, motivating the additional input-width heuristic; four-thread OpenMP prototype (static row partition, threshold rows>=128 and stage stored terms*lanes>=100000) regressed multiple cases including dense-row/64 (24.961 -> 66.371 us) and new-medium-deep/128 (79.521 -> 321.407 us) versus serial compact variant. Host has four-core quota; these measurements do not rule out a better persistent-worker design on other hosts. OpenMP code and build dependency not retained.

Raw [final measurements](csr-chain-compact-i32-ab.csv), 924 records (770 execution batches, 154 preparation samples), blob 60dcfb90d72ba7c3122682f1f463ed7e0b4ae544. [Modular experiment](csr-chain-compact-i32-modular-experiment.csv), [unconditional storage experiment](csr-chain-compact-i32-unconditional-experiment.csv), [OpenMP experiment](csr-chain-compact-i32-parallel-experiment.csv). Experiments used only 32/64/128 lanes, identical layouts and same oracle; OpenMP compared the selected serial candidate to its parallel prototype, not to the previous released int64 baseline.

### Verification

Both SIMD and forced-portable release builds passed existing projected (15,047 exact vector comparisons), dense batch (12,575), and single/ownership (2,000) suites per build, plus 320 concurrent calls per suite per build (59,244 exact comparisons, 1,920 concurrent calls across both builds). Targeted 60-pattern validator compared old/new dense and projected modes, including exact i32 boundary, fallback above boundary, negative values, larger signed int64, and late overflow; 14,208 successful vector oracle comparisons per validator run counting both old and new, 44 arithmetic-rejection checks and 240 INT64_MIN unchanged-output checks per run. Both new SIMD and forced-portable builds passed (28,416 comparisons including repeated baseline checks). Targeted standalone ASan/UBSan smoke passed on both for exact threshold, fallback, overflow and logical byte boundary. Added full Python regression and standalone sanitizer fragment. Full local checkout unavailable; complete remote CI required, no local full-suite count.

Reproduction (the existing adaptive-prune benchmark is unchanged):
```bash
git show 3c87266c4f9a6f3f1471efd20f691a89f612bef0:native/src/gtc.cpp > /tmp/old.cpp
git show 631d3753c4a42652a5c7931d4e750e7355f904ba:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_adaptive_prune_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_compact_i32_validate.py /tmp/old.so /tmp/new.so
```

Next investigate arbitrary-count SIMD, selective per-stage mixed-width certificates, reusable caller-owned workspace and stronger end-to-end/independent evidence. Multicore not retained; general matrix-matrix chains, physical allocation accounting and full public Python timing remain open.

## Arbitrary-count SIMD and certified mixed-width chain prefixes — 2026-12-15

Source commit 1fd88c27125f6a65e9d555c35d28765b8ef658bd. Prior compact-i32 exact-head CI passed on 0c73955 (49465641689). No public API or ABI change.

### Design and correctness

On x86-64 hosts with runtime AVX-512F+DQ support, previously scalar batch counts >=5 now use full eight-lane int64 SIMD groups and a masked tail (including counts 5–7, where only the tail is used). Inactive tail lanes load as zero and stores are masked, preserving logical buffer lengths and the exact maximum-magnitude reduction. Existing fixed-count paths are preserved; add fixed 24/48/96 int64 templates and 48/96 compact-int32 specializations. Counts 1–3 remain scalar; count 4 retains existing AVX-512VL detection. Forced-portable build retains scalar fallback. No unconditional ISA requirement.

For compute-heavy batches of 32/48/64/96/128 vectors meeting the existing work and input-density heuristic, keep the existing whole-chain compact int32 proof and fast path. If that sufficient proof fails but the first evaluated stage certifies int32, execute a compact narrow prefix. At each subsequent stage check the original int64 input-magnitude limit, and certify int32 with the original maximum coefficient and row width against the actual maximum of the preceding computed block. The narrow partial sums fit within +/-INT32_MAX; maximum discovery covers all computed rows and lanes (including unreferenced active rows). If int32 no longer suffices but int64 does, widen the previous stage's exact stored slots (including the compact shared zero) once into private int64 scratch, then resume the existing int64 stage loop at the correct stage. Do not attempt to narrow again after widening. If the original int64 check fails, reject before publishing any output. Zero shortcuts follow original evaluation order. No change to endpoint layout, conservative arithmetic acceptance, logical byte budgets or structural work charge. Mixed mode can temporarily own narrow and wide work allocations at the transition; no measured memory reduction or reusable workspace. No shared mutable plan state. No approximate arithmetic or reassociation.

### Matched projected-to-projected A/B

Six fixtures: four previously measured configurations (wide4096, dense-row, deep-medium, medium-deep) and two purpose-built mixed-width cases (mixed-dense = three 128x128 matrices at 20%; mixed-deep = four 96x96 matrices at 10%; coefficients of the leftmost matrix multiplied by 2^25, causing the whole-chain i32 certificate to fail while allowing a narrow prefix). These are diagnostic workloads chosen for this optimization, not independent holdouts. Seven lane counts: 9,17,24,48,64,96,127. Prepacked input and preallocated output, identical projected layouts and right association; independent Python integer oracle after warmup and every timed batch, with conservative fixture bounds independently checked. Seven alternating timing batches per method/configuration, 30 invocations per batch at widest dimension <=4096; seven alternating preparation measurements per method/case. Creation/free, packing, coordinate export, reconstruction and full Python wrapper excluded from execution timing, but internal packing and widening included. Isolated GCC C++17 -O3 warnings-as-errors build on AMD EPYC 9V74, AVX-512F/DQ/VL, single-thread environment variables. Baseline suffix 202a0103b2dd8252f406d3d406b96c06a0b70783; tested candidate suffix 6f399844d7bfc9072c21299e0dce37e9748b71c1. Same local default-budget guard and preceding CSR prefix. Full repository checkout unavailable locally. No new SciPy comparison; no claim about full Python performance. Median microseconds per complete batch.

| Case / density | Vectors | Previous | Candidate | Speedup |
|---|---:|---:|---:|---:|
| wide4096 / 0.02% | 9 | 194.117 | 122.921 | 1.58x |
| wide4096 / 0.02% | 17 | 277.380 | 173.237 | 1.60x |
| wide4096 / 0.02% | 24 | 346.226 | 97.695 | 3.54x |
| wide4096 / 0.02% | 48 | 677.762 | 147.235 | 4.60x |
| wide4096 / 0.02% | 64 | 203.676 | 202.191 | 1.01x |
| wide4096 / 0.02% | 96 | 1254.009 | 302.243 | 4.15x |
| wide4096 / 0.02% | 127 | 1609.628 | 824.276 | 1.95x |
| dense-row / 20% | 9 | 46.787 | 36.622 | 1.28x |
| dense-row / 20% | 17 | 80.580 | 43.749 | 1.84x |
| dense-row / 20% | 24 | 101.709 | 19.347 | 5.26x |
| dense-row / 20% | 48 | 189.991 | 22.597 | 8.41x |
| dense-row / 20% | 64 | 30.168 | 32.236 | 0.94x |
| dense-row / 20% | 96 | 340.511 | 47.399 | 7.18x |
| dense-row / 20% | 127 | 449.413 | 190.055 | 2.36x |
| deep-medium / 0.03% | 9 | 88.722 | 57.543 | 1.54x |
| deep-medium / 0.03% | 17 | 120.898 | 73.644 | 1.64x |
| deep-medium / 0.03% | 24 | 144.265 | 46.321 | 3.11x |
| deep-medium / 0.03% | 48 | 275.624 | 60.290 | 4.57x |
| deep-medium / 0.03% | 64 | 74.403 | 76.900 | 0.97x |
| deep-medium / 0.03% | 96 | 533.180 | 129.568 | 4.12x |
| deep-medium / 0.03% | 127 | 689.029 | 327.549 | 2.10x |
| medium-deep / 0.9% | 9 | 56.743 | 36.706 | 1.55x |
| medium-deep / 0.9% | 17 | 85.584 | 47.009 | 1.82x |
| medium-deep / 0.9% | 24 | 166.643 | 19.203 | 8.68x |
| medium-deep / 0.9% | 48 | 307.209 | 26.561 | 11.57x |
| medium-deep / 0.9% | 64 | 34.762 | 35.458 | 0.98x |
| medium-deep / 0.9% | 96 | 354.809 | 52.774 | 6.72x |
| medium-deep / 0.9% | 127 | 462.414 | 187.962 | 2.46x |
| mixed-dense / 20% | 9 | 49.561 | 37.052 | 1.34x |
| mixed-dense / 20% | 17 | 81.578 | 46.290 | 1.76x |
| mixed-dense / 20% | 24 | 97.072 | 15.598 | 6.22x |
| mixed-dense / 20% | 48 | 179.727 | 27.498 | 6.54x |
| mixed-dense / 20% | 64 | 56.404 | 34.673 | 1.63x |
| mixed-dense / 20% | 96 | 344.593 | 58.976 | 5.84x |
| mixed-dense / 20% | 127 | 459.781 | 192.026 | 2.39x |
| mixed-deep / 10% | 9 | 20.521 | 15.427 | 1.33x |
| mixed-deep / 10% | 17 | 38.212 | 18.860 | 2.03x |
| mixed-deep / 10% | 24 | 41.957 | 8.547 | 4.91x |
| mixed-deep / 10% | 48 | 83.629 | 12.192 | 6.86x |
| mixed-deep / 10% | 64 | 23.882 | 17.491 | 1.37x |
| mixed-deep / 10% | 96 | 145.437 | 25.462 | 5.71x |
| mixed-deep / 10% | 127 | 197.353 | 83.429 | 2.37x |

39/42 medians lower. All 36 configurations with newly vectorized counts improved, including medium-deep/48 (307.209 -> 26.561 us, 11.57x), dense-row/48 (189.991 -> 22.597 us, 8.41x), mixed-deep/48 (83.629 -> 12.192 us, 6.86x). At 64 lanes, mixed-dense (56.404 -> 34.673 us, 1.63x) and mixed-deep (23.882 -> 17.491 us, 1.37x) improve on the mixed-prefix candidate. Three other 64-lane cases regress: dense-row 30.168 -> 32.236 us (~6.9% longer), deep-medium 74.403 -> 76.900 us (~3.4% longer), medium-deep 34.762 -> 35.458 us (~2.0% longer). These unchanged whole-chain path timings may reflect shared-host variation/code placement; no proven speedup for existing fixed counts in general. Earlier dynamic-only variant (with mixed prefix but before fixed 24/48/96 specializations) retained as experimental evidence. Its 42/42 lower medians are from a different run, not the final candidate. Do not multiply prior speedup ratios. No statistical superiority or general workload claim.

| Case | Old preparation us | New preparation us |
|---|---:|---:|
| wide4096 | 209.483 | 212.357 |
| dense-row | 21.312 | 21.091 |
| deep-medium | 98.908 | 106.349 |
| medium-deep | 22.373 | 23.565 |
| mixed-dense | 20.781 | 20.641 |
| mixed-deep | 8.994 | 9.084 |

Creation code unchanged; two of six preparation medians lower, no claimed preparation acceleration. Raw [final data](csr-chain-mixed-ab.csv) 672 records (588 execution batches, 84 creation samples), blob 723218a1d93766b31171fb94424263c92c900cce; [initial experiment](csr-chain-mixed-initial.csv) 672 records, blob 01e7d84e3aafab840b9ba496818d51775ba6b6d7. No physical allocation benchmark or new independent holdout.

### Verification and reproduction

Isolated SIMD-enabled and forced-portable release builds passed existing projected (15,047), dense batch (12,575), and single/ownership (2,000) exact oracle comparisons per build (59,244 across both), plus 1,920 concurrent calls across both builds. New 173-configuration validator covers all 1..128 counts, compact and full narrow-to-wide transitions, cancellation, int64 rejection, negative values, INT64_MIN and unchanged outputs. 40,384 exact vector comparisons per run across old and new dense/projected paths; 80 unchanged arithmetic rejection checks per run; both candidate builds passed (80,768 comparisons including repeated baseline checks). Previous compact-i32 validator rerun, 14,208 exact comparisons and 44 arithmetic rejections per run, both passed. Targeted isolated ASan/UBSan smoke passed on both builds with exactly sized input/output buffers, all counts, compact shared-zero widening and late rejection. Added full Python regression and standalone sanitizer fragment. Exact tested source and data blob hashes verified. Full integration CI required; no claimed full local-suite count.

```bash
git show 0c73955bdb2157e90dfde0c48759735b1ed4eaeb:native/src/gtc.cpp > /tmp/old.cpp
git show 1fd88c27125f6a65e9d555c35d28765b8ef658bd:native/src/gtc.cpp > /tmp/new.cpp
python benchmarks/csr_kernel_harness.py /tmp/old.cpp /tmp/old.so
python benchmarks/csr_kernel_harness.py /tmp/new.cpp /tmp/new.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/csr_chain_mixed_ab.py /tmp/old.so /tmp/new.so
python benchmarks/csr_chain_mixed_validate.py /tmp/old.so /tmp/new.so
```

Next investigate reusable caller-owned workspace (not implemented here), selective narrowing after wide stages, stronger independent and full Python performance evidence, physical allocation accounting, and general sparse matrix-matrix chains. Multicore remains experimental.
