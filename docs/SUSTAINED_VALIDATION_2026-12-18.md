# Sustained execution and model validation, 18 December 2026

This work continues from e2e35dc. The [machine-readable results](sustained-results-2026-12-18.json) record local measurements on an AMD EPYC 9V74 CPU, two inference threads, PyTorch 2.10.0+cpu, Transformers 4.57.1 and OpenBLAS 0.3.29. The host is shared. Treat wall times as measurements of these runs only.

## Corpus and prefill

| Parallel norm and GELU | Fused scorer used by | Dense median (s) | Native median (s) | Speedup | Agreement | NLL change | All gates |
|---|---|---:|---:|---:|---:|---:|---|
| No | Native | 6.778 | 5.802 | 1.168× | 99.54% | -0.000676 | Miss |
| No | Both | 6.998 | 6.210 | 1.127× | 99.54% | -0.000676 | Miss |
| Yes | Native | 7.243 | 5.702 | 1.270× | 99.54% | -0.000676 | Pass |
| Yes | Both | 6.633 | 5.264 | 1.260× | 99.54% | -0.000676 | Pass |

Both final runs met the three gates on 4095 targets. The same-scorer control reached 1.260×. The table retains the two preceding misses. Speedup is sensitive to host load, including the dense baseline. The runs reuse the same token slice and provide no independent evidence of generalization to another split or a larger model.

The matched comparisons use batches of up to four independent 64-token windows at stride 32 on the pinned WikiText-2 raw test split, starting at token 98304. Both runtimes consume the same inputs and project the same rows. Four alternating rounds follow warm-up. Speedup is the ratio of median elapsed times. The control gives both paths the same scoring implementation. For quality, each timed path must reproduce every prediction on a separate PyTorch replay. The native scorer must agree with the replay in mean loss within 0.000002. Both NLLs used for admission come from FP64 cross entropy over the original FP32 logits. The original FP32 scorer differed from fused scoring by about 0.0000052 on a diagnostic prefix. No quality tolerance was widened.

The model policy uses validation of quantized rows against held-out activations, absolute and relative tolerances of 0.0001, and 16-bit vocabulary tables. The strict gates are at least 1.25× speedup and 98% top-1 agreement, with NLL increase at most 0.005. Larger datasets, other processors and the 2.8B model require separate results. A failure at the previous head came from selecting a fixed tile that exceeded the 8 MiB BLAS budget. Widths 10240 and 16384 now use 192 and 128 rows respectively. A regression test constructs and executes the 10240-wide projection.

| Prompt length | Output | Confirmed native route | Paired speedup vs ONNX FP32 | Passed against all admitted baselines |
|---:|---|---|---:|---|
| 8 | All | native_panels | 1.275× | Yes |
| 64 | All | native_panels | 0.755× | No |
| 64 | Last | native_panels | 0.854× | No |
| 128 | Last | None | No confirmed route | No |

On this host, only the eight-token case cleared every admitted baseline. Dynamic INT8 was faster for that workload but missed the reference quality requirements. For the 128-token last-output task, calibration and holdout did not yield a confirmed native route.

The panel kernel handles groups of eight directly and reuses the packed weights for up to 256 prompt rows. The prefill check fixes a native route on six calibration prompts and compares it against each quality-admitted baseline on six other prompts. It requires median and p95 improvements, at least 1.05× paired median speedup and a one-sided paired sign probability of at most 0.05. Each workload is assessed separately.

## Resource use and route selection

In the final native-scoring comparison, three repeated calls with fresh outputs peaked at 25,757,672 additional traced bytes. With a caller-owned 25,755,648-byte buffer allocated up front, the additional peak was 1,816 bytes. All replayed logits had identical SHA-256 digests and native vector capacities were unchanged. This measures Python and NumPy traced allocation during calls. It excludes the preallocated buffer, C++ allocator overhead, BLAS internals and process RSS. AVX-512 panel storage adds 89,260,032 bytes.

For a known workload, pass `--mix PREFILLS DECODES CORPORA` to `benchmarks/compare_model_receipts.py`. Each corpus unit is an entire measured corpus run. A positive corpus count requires `--require-corpus`. The user may specify `--memory-ms-per-gib` to price one resident peak in addition to the hard memory constraint. Selection removes records outside quality or resource limits, then ranks the Pareto frontier by estimated service time plus the specified memory cost. All-zero counts, invalid prices and missing measurements are checked. The estimate excludes queuing, contention and switching. Batched routes use their own matched dense control. They cannot inherit unbatched fixture measurements.

## Pretrained NeoX

| Pythia-6.9B body policy | Positions | Agreement | NLL change | Peak RSS | Cached median | Quality |
|---|---:|---:|---:|---:|---:|---|
| INT8 per row | 3 × 32 | 94/96 (97.92%) | −0.000118 | 7.46 GiB | 621 ms | Rejected |
| INT8 per 64 features | 4 × 64 | 249/256 (97.27%) | −0.000322 | 7.77 GiB | 754 ms | Rejected |

Both policies keep 16-bit vocabulary tables. The ordinary sample starts at test token 81920. The grouped sample starts at token 172032. The second run used a separate region of WikiText-2 after the first missed the agreement threshold. The original batched 256-position attempt exhausted host memory while regressions were running. The completed retry used one reusable 64-token window at a time in isolation. Different samples, batch sizes and contexts preclude ranking these policies. Neither cleared both quality gates. Maximum cached versus independent-window logit differences were 0.000332 and 0.000309. No use of the dense reference to correct predictions is permitted in these results.

The dense oracle loads the pinned 6.9B checkpoint one layer at a time and saves the reference logits. A separate process builds the entire resident native model from memory-mapped tensors. Both processes verify SHA-256 for both source shards. Only the resident process contributes to the reported serving peak. Timings include a single prefill and eight cached one-token samples after a separate prompt. This is a bounded serving check. Full-model dense throughput, cold-start service objectives and full-corpus 7B accuracy remain unmeasured.

The pretrained 70M model used unchanged RoPE frequencies and a 32768-position cache. The normal cache limit remains 120000000 bytes. A larger allocation requires an explicit byte budget capped at 1 GiB. Long attention projects at most 64 queries against one head at a time and masks future keys before normalisation. Native FP32 agreed with PyTorch SDPA on the top prediction at 2048, 8192, 8193, 16384, 16385, 32767 and 32768 tokens. Maximum absolute logit difference was 0.015625. KV capacity stayed at 805306368 bytes. Only the position limit was extended. Positions above 2048 are extrapolation. This does not measure comprehension or retrieval quality.

## Adaptive training

All 70426624 parameters received gradients. Each run trained on 32768 WikiText-2 training positions over 128 updates. Validation used 2048 fixed positions from the separate validation split. All 24 body projections chose INT8 or INT16 per row, retaining FP32 masters for AdamW. On reload into an unparametrized model, all validation logits matched exactly.

| Seed | Initial NLL | Step 64 | Step 128 | Rows changing precision | Checkpoint bytes |
|---:|---:|---:|---:|---:|---:|
| 4321 | 4.8021 | 4.4738 | 4.3885 | 1283 | 235050528 |
| 4322 | 4.8021 | 4.4195 | 4.3676 | 1247 | 235024416 |
| 4323 | 4.8021 | 4.5208 | 4.4081 | 1300 | 235035168 |

These are early learning curves. Training to a plateau, a matched dense training baseline, optimizer-state restoration and larger-scale convergence remain open.

## Verification and release limits

Passing both `input_width` and `input_radius` to `compile_shared_graph` requires a checked numerical certificate. The FX verifier checks a rational forward-error bound for each reachable node of a supported frozen graph. Its separate replay reads both graphs and checks inequalities for affine maps, ReLU, addition and multiplication. It accounts for changed coefficients, binary32 rounding and gradual underflow, with explicit shape and overflow guards. It assumes round-to-nearest and bounded binary32 inputs. The checker shares graph parsing with the producer. It does not certify attention, normalization, transcendental functions, arbitrary compiler changes or a complete Transformer.

Release and ASan/UBSan CTest each passed both native contracts. Valgrind Memcheck on both release binaries reported zero errors and zero definitely, indirectly or possibly lost bytes. LeakSanitizer was disabled on this traced host. The native tests include 600 randomized window trials and 256 randomized scoring trials with malformed-input checks. The Python suite passed 494 tests and skipped the CUDA-only test. The distribution smoke verified the sdist, pure wheel, external shared library and the optional native Linux wheel.

No CUDA device or usable AMX tile support was present. The dedicated workflows require compatible runners. The CUDA comparison alternates execution order, synchronizes, verifies every timed output against an integer CPU oracle and identifies the loaded binaries. The AMX check rejects timed fallback and compares each sample against the native reference. Neither produces evidence of acceleration on this CPU.

## Reproduction

Run the memory-intensive 6.9B trials in isolation. For the grouped serving trial the local process used `MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=131072`.

Use an empty output directory, a Release CMake build with OpenBLAS and the pinned model dependencies in the native mixed evidence workflow. The default Python wheel takes a separately installed native library. On Linux, build a platform wheel with `GTC_BUILD_NATIVE=1 python -m build --wheel`. The build requires CMake, a C++17 compiler and GMP development headers. The wheel includes the tested shared library. Use `axiom_gtc.native_library.bundled_library()` for its path. System libraries including GMP and any enabled OpenMP or OpenBLAS dependencies must be available on the target. Cross-platform or manylinux portability has not been established.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export GTC_NATIVE_LIBRARY="$PWD/build/native/libaxiom_gtc_native.so"
RUN_PANELS=1 bash scripts/validate_workloads.sh build/sustained
python benchmarks/onnx_native_model.py --path build/sustained/model --library "$GTC_NATIVE_LIBRARY" --panel-prefill-only
for phase in reference resident; do
  python benchmarks/resident_neox.py "$PYTHIA_69B_SNAPSHOT" --large --phase "$phase" --reference build/large-ref.safetensors
  MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 python benchmarks/resident_neox.py "$PYTHIA_69B_SNAPSHOT" --large --extended --grouped --phase "$phase" --reference build/large-extended.safetensors
done
bash scripts/check_distribution.sh
```

Omit panel options on hosts without AVX-512F/BW. The full ONNX comparison loads additional runtime policies and can require substantially more memory than the dedicated prefill subset.
