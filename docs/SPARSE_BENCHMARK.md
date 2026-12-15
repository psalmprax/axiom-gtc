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
