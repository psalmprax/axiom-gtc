# Independent R26 native CSR-chain CPU benchmark

Current code under test: `72ceb6412f0703d91a8bb591f1da6462f6ea450c` (stage). This is an independently authored full-API comparison, not a new speedup implementation or a benchmark of all GTC algorithms. No existing runtime selection changed. The actual production native library was built, not a sliced kernel harness: SHA-256 `cf24dafdfe49701fe43fb07d57124e3c39117c4642df040d6c2e54e5dbc177fe`. Exact `native/src/gtc.cpp` hash and compiler versions are recorded in [results.json](evidence/independent-kernel-r26/results.json).

## Protocol

- AMD EPYC 7763, x86-64 cloud VM, CPU affinity `{5}`, one CPU per worker. The host provides AVX2 but not AVX-512; the optional AVX-512 CSR batch fast paths cannot be evaluated on this machine. All observed numerical thread pools report one thread, and OMP/OpenBLAS/MKL/BLIS/NumExpr environments are pinned to one. The native sparse paths use no additional worker threads. No dedicated-host, stable clock, or energy claims.
- Seven independently frozen synthetic signed-integer CSR-chain fixtures cover tiny, typical sparse, rectangular, random wider sparse, deliberately structurally sparse, dense-row adverse and empty workload. Four different input blocks per fixture. Each expected output independently computed via Python arbitrary-integer row accumulation, with every output element checked after each call. Every product and absolute intermediate partial sum is bounded by the recorded absolute row-sum propagation, below `2**53`; therefore FP64 methods give mathematically exact integer results for the admitted panel. Arbitrary-precision, general rational and real production model workloads are **not** compared here.
- Compared actual public `NativeEngine.prepare_csr_chain_i64`/`prepare_projected_csr_chain_i64` and `execute_batch` against three independent established libraries: SciPy 1.17.0 `csr_matrix` int64, NumPy 2.3.5 dense FP64 BLAS, and PyTorch 2.8.0+cpu CSR and dense FP64. For every method the returned object is a complete dense int64 NumPy block. Projected GTC pays input gather and full result scatter; all FP64 routes pay input/output cast. No prepared result cache. The fastest external backend is selected retrospectively only to describe observed comparison, not as a practical router.
- Independently shuffled order, two fresh processes per method/case (84 completed), 5 warmup/first-call checks plus 60 warmed calls per process (5 blocks of 12), all checked outside timed interval. Startup = parent process spawn until import-ready; setup includes canonical CSR representation conversion and prepared plan/engine creation; first call measured alone; warm call includes conversion, checked execution, and complete dense output. Import, fixture creation and independent oracle are excluded from warm timing. OS file and hardware caches were not artificially flushed. Two process repetitions are insufficient for statistical superiority; within-process calls are not independent replicates.
- Raw per-call wall/CPU measurements, first call, startup, setup, current RSS before/after, process peak RSS and logical retained payload are published. Filepath strings in threadpool observations were normalized to library basenames only. Memory RSS includes interpreter, library imports, source fixtures and work arrays rather than allocator-isolated kernel memory. Logical native plan payload excludes objects, allocator overhead and execution scratch. Separately listed NumPy gather/scatter coordinate arrays are also retained for the projected wrapper. No physical energy meter was available; CPU time is not power or energy.

## Results: full-API warm latency (microseconds, pooled median)

| Fixture | Dimensions | Batch lanes | GTC plan | GTC projected | SciPy CSR i64 | NumPy dense f64 | Torch CSR f64 | Torch dense f64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | [64, 64, 64, 64] | 1 | 28.65 | 41.15 | 21.06 | 12.24 | 49.40 | 30.44 |
| medium_sparse | [256, 256, 256, 256] | 16 | 85.00 | 109.29 | 93.96 | 321.12 | 87.93 | 738.12 |
| rectangular | [96, 512, 256, 192] | 4 | 65.56 | 79.61 | 99.67 | 212.62 | 73.15 | 517.32 |
| wide_sparse | [1024, 1024, 1024, 1024] | 16 | 211.21 | 264.02 | 175.49 | 5,292.51 | 195.31 | 11,869.55 |
| wide_structural | [1024, 1024, 1024, 1024] | 16 | 71.02 | 63.42 | 52.90 | 5,626.49 | 131.88 | 12,136.24 |
| dense_row | [128, 128, 128, 128] | 64 | 1,444.86 | 1,455.34 | 1,583.68 | 255.84 | 742.88 | 401.55 |
| empty | [512, 512, 512] | 16 | 28.92 | 28.74 | 20.27 | 1,080.95 | 60.69 | 1,829.15 |

All 84 fresh processes completed; **5,460 complete output comparisons, zero mismatches, maximum absolute error zero**. There are 5,040 timed warmed calls. See [summary.csv](evidence/independent-kernel-r26/summary.csv) for p95, per-process median ranges, process CPU time and throughput (vectors/s), startup/setup/first-call latency, and measured memory. [results.json](evidence/independent-kernel-r26/results.json) retains individual samples and exact fixture/expected-output hashes.

Only two of seven pooled medians favor GTC over the strongest tested external method: medium sparse (~1.03×) and rectangular (~1.12×), both ordinary GTC plan. GTC won only one of two process rounds in each; neither advantage is independently replicated in both rounds. Tiny dense BLAS, wide sparse SciPy/PyTorch, structural sparse SciPy, dense-row NumPy and empty SciPy all remain faster. The largest loss is dense-row GTC vs NumPy (~5.65× slower). GTC beats SciPy alone in three of seven cases, not a general external advantage. This honest result argues for policy selection or native kernel optimization, not universal promotion.

### Cost and resource trade-offs

- On the 1,024-wide deliberately structured case, ordinary GTC's retained logical payload is 7,404 bytes vs SciPy's 18,924 bytes (~60.9% smaller); projected GTC retains 7,532 bytes plus 512 bytes of wrapper coordinate arrays. NumPy dense uses 25,165,824 bytes for operands. Nevertheless SciPy is faster: 52.90 µs vs projected GTC 63.42 µs. Shape-aware compact metadata is useful but not enough for a latency claim. On ordinary random sparse cases GTC/SciPy logical storage is usually similar.
- GTC plan peak process RSS 31.0–32.4 MiB across cases vs SciPy about 46.4 MiB and Torch about 204–234 MiB. NumPy has lower RSS than GTC on several small cases and considerably higher on wide dense representations. Process library footprint differs; this is not isolated kernel working-memory accounting.
- Startup/import: typical GTC ~210–285 ms, SciPy ~340–380 ms, NumPy ~140–180 ms, Torch ~1.6–2.1 s on this cloud host. Actual setup favors external sparse implementations: on medium sparse GTC 8.06 ms vs SciPy 0.36/Torch CSR 1.01 ms; rectangular GTC 23.77 ms vs SciPy 0.59/Torch CSR 1.10 ms. First calls and full reuse amortization should be charged when comparing deployment. Dense-row GTC setup 45.42 ms. Do not extrapolate warm-only medians to startup or single-query services.
- GTC's signed-int64 checked native API rejects a `2**62 * 4` overflow (exact result `2**64`); both NumPy and SciPy int64 wrap to zero. At `2**53+1` GTC, NumPy i64 and SciPy i64 return the exact value while FP64 rounds down; FP64 routes must remain excluded by preflight. This is a correctness/contract benefit, not a speed comparison on different arithmetic domains.

### Next engineering priorities

The existing Python sparse-to-owned-CSR construction is a substantial setup bottleneck; benchmark an API accepting validated typed caller-owned CSR buffers without materializing full Python coordinate tuples, including equivalent overflow and memory contract tests. Investigate AVX2 kernels rather than assuming AVX-512 availability. Route dense and tiny workloads to the measured best specialized backend; wide compact input/output projection needs public gather/scatter and validation cost included. Re-evaluate on actual matrix/model traces, additional host types, unbiased larger workload panels and a physical power meter before broader claims.

## Reproduction

Use a clean checkout at the pinned base plus this diagnostic. The machine lacked CMake, so the complete native production sources were built with release flags equivalent to the relevant native CMake target (OpenMP enabled; optional OpenBLAS NeoX prefill not configured, irrelevant to this CSR path):

```bash
mkdir -p build/native
# GMP headers/libs and GCC required.
g++ -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Werror -fPIC -shared \
  -fopenmp -DGTC_NEOX_OPENMP=1 -I native/include \
  native/src/{gtc,neural,neural_parity,neural_training,neural_hybrid,neural_graph,mixed_decode,linear_circuit,latent_executor,neox_executor,corpus_score}.cpp \
  -o build/native/libaxiom_gtc_native.so -lgmpxx -lgmp -lpthread
python -m pip install numpy==2.3.5 scipy==1.17.0 threadpoolctl
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src python benchmarks/independent_r26/benchmark_csr_chain.py \
  --library build/native/libaxiom_gtc_native.so --output /path/to/fresh/output --cpu 5 --rounds 2 --blocks 5
python benchmarks/independent_r26/summarize.py /path/to/fresh/output/results.json /path/to/fresh/output/summary.csv
PYTHONPATH=src GTC_NATIVE_LIBRARY="$PWD/build/native/libaxiom_gtc_native.so" \
  python -m unittest discover -s tests -p 'test_csr_chain*.py' -v
PYTHONPATH=src python -m unittest discover -s tests -p 'test_independent_csr_chain_r26.py' -v
```

Run only on a permitted visible CPU, choosing a replacement for `--cpu 5` when required. Reproduced timings will vary. Existing CSR-chain and receipt tests: **27 + 3 = 30 passes**, including malformed/overflow/budget paths and deterministic fixture/receipt coverage; no timing threshold in tests. No hosted CI or physical hardware claims.
