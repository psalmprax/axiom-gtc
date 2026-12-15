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
