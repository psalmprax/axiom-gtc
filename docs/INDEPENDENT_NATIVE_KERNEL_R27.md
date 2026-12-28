# R27 checked typed CSR chain and AVX2 implementation

Baseline live stage `aceedd6e530762c92764717e141ab31cbfd9b881`, previously independently benchmarked full API in [R26](INDEPENDENT_NATIVE_KERNEL_R26.md). R27 retains exact signed-int64 contract, adds optional ABI-10 functionality and **does not silently delegate to external libraries**. Published here are implementation, bounded positive and negative evidence, not a blanket claim of superiority. All three panels used the actual full production native library, pinned single CPU5 on AMD EPYC 7763 (AVX2, no AVX512), the same NumPy 2.3.5/SciPy 1.17.0/PyTorch 2.8.0+cpu versions in the initial comparison, and independent Python arbitrary-int row oracles. No physical energy meter was available.

## Implementation

1. `CSRMatrixI64.from_csr_buffers(shape, row_offsets, columns, values)` owns canonical native-endian typed CSR snapshots without materializing Python coordinate tuples. Strict dimensionality, buffer size, signedness, row offsets, strictly increasing columns, coefficient nonzero/range and no concurrent mutation; native plan independently checks again.
2. `NativeEngine.prepare_csr_chain_buffers_i64` directly snapshots `(shape, offsets, columns, values)` descriptors through the independently checked native plan creator, skipping redundant Python CSR construction. Read-only input buffers are copied, writable contiguous native-endian typed buffers borrowed only during creation; retained plan owns its snapshot. Original logical memory/work limits and older binary ABI remain valid.
3. `plan.execute_batch_buffer` accepts contiguous native signed-int64 input with optional disjoint caller-owned output. A new optional ABI10 native bounded call scopes input/output limits internally, restoring prior thread-local limits, instead of exchanging unrelated planner candidate/state limits. Older ABI10 libraries use existing checked paths. Read-only input is copied, writable input borrowed. On error the caller output is unchanged.
4. Runtime feature-detected AVX2 int32 vector batches for lane counts 4,8,16,24,32,48,64,96,128 **only when existing whole-chain conservative signed bound certifies every product and partial sum fits int32**; widened final output is exact. Native int64 fallback uses exact low-half multiply via 32-bit subproducts on eligible wide AVX2 batches, equivalent to signed arithmetic under per-stage conservative no-overflow bounds. Fixed scalar lanes 1,2,3 avoid dynamic inner-loop overhead. AVX512 routes on capable hosts retained; no AVX512 speed claim on this host. Scalar build remains possible with `GTC_DISABLE_BATCH_SIMD`.
5. `plan.bind_batch_buffers` is an explicit reusable-output path for stable, writable, disjoint input/output storage. One-time PEP3118 buffer admission; closure retains exported views, native arithmetic/work/byte checks repeat every call. Update contents between calls, not concurrently; output object reused and mutable. A closed plan invalidates the bound callable; rejected arithmetic leaves prior output unchanged. This optional contract is not the same as a fresh-output API.

```python
with engine.prepare_csr_chain_buffers_i64([(shape, rp, ci, coefficients)], projected=False) as plan:
    fresh = plan.execute_batch_buffer(x, lanes)  # fresh array('q') output
    run = plan.bind_batch_buffers(fixed_x, lanes, fixed_y)
    run()  # checked result in fixed_y
    # change fixed_x contents before next run, not shape/type
```

## Main fresh-output matched panel

Source checkpoint first candidate `f8be4705d01ad7947e85eb48923f86c2ee48b855`; baseline full native SHA `cf24dafdfe49701fe43fb07d57124e3c39117c4642df040d6c2e54e5dbc177fe`, first candidate SHA `20db44083e61036ea3ae129c90de5bc312968d8147479698bdb3199a2eca3006`. Seven frozen R26 fixture **and expected-output hashes byte-identical** plus four new heldouts (rectangular, 1536-wide sparse, dense, wide int64/3 lanes). Eight methods × 11 cases × 2 fresh processes = 176; 11,440 output comparisons, zero mismatches/absolute error. Same R26 timing contract: independent shuffled process/method order, 60 warmed calls plus first call/four checks, per-call packing/output reconstruction included, setup includes canonical format and engine initialization, no output reuse. FP64 competitors admitted only with certified absolute intermediate bound <=2^53. The complete [raw data](evidence/independent-kernel-r27/results.json) and [summary](evidence/independent-kernel-r27/summary.csv) include cold setup, startup, process and wall time, memory, throughput and p95. Below: best ordinary/projected GTC medians selected retrospectively, compared with best external method, all microseconds. A win is not a deployed automatic selector.

| Fixture | Old best GTC | New best GTC | Best external | Old/new | External/new | New fastest process rounds |
|---|---:|---:|---:|---:|---:|---:|
| tiny | 24.29 | 17.81 | 14.11 (numpy_dense_f64) | 1.36× | 0.79× | 0/2 |
| medium_sparse | 100.05 | 28.38 | 85.06 (torch_csr_f64) | 3.53× | 3.00× | 2/2 |
| rectangular | 56.70 | 29.03 | 79.06 (torch_csr_f64) | 1.95× | 2.72× | 2/2 |
| wide_sparse | 169.88 | 33.12 | 166.12 (scipy_csr_i64) | 5.13× | 5.02× | 2/2 |
| wide_structural | 34.56 | 25.21 | 33.49 (scipy_csr_i64) | 1.37× | 1.33× | 2/2 |
| dense_row | 1,144.28 | 100.22 | 180.87 (numpy_dense_f64) | 11.42× | 1.80× | 2/2 |
| empty | 31.59 | 22.87 | 23.37 (scipy_csr_i64) | 1.38× | 1.02× | 1/2 |
| holdout_rect | 72.89 | 28.79 | 53.59 (torch_csr_f64) | 2.53× | 1.86× | 2/2 |
| holdout_wider | 664.37 | 71.28 | 213.41 (scipy_csr_i64) | 9.32× | 2.99× | 2/2 |
| holdout_dense | 469.73 | 64.96 | 204.69 (numpy_dense_f64) | 7.23× | 3.15× | 2/2 |
| holdout_wide_i64 | 55.01 | 50.40 | 25.22 (scipy_csr_i64) | 1.09× | 0.50× | 0/2 |

All 11 pooled GTC medians improved relative to same-host stage baseline (1.09–11.42×); 9/11 pooled wins vs strongest external, **8/11 repeated fastest in both fresh-process rounds**. Dense-row loss is reversed (previous GTC >1 ms, candidate 100 µs, NumPy 181 µs). Wide random/structural and heldout dense/wider improved substantially. Empty pooled win is only 1.02× and not repeated; fresh tiny and wide int64/3-lane still lose. These are bounded mathematical workloads, not production-model, GPU, full-toolchain or cross-platform speed claims. Two process repetitions are insufficient for statistical superiority; within-process calls are not independent replicates.

## Follow-up native direct setup and wide fallback

Second source checkpoint `91426d824499f36a2866242e8207ced483ffe94e`; full native SHA `364d94b7cbe2a08807bfe7a5c043cfef3ce74a06563700177ea0f506418f1bed`. On seven frozen cases plus wide-domain 3-lane holdout, compare first-candidate typed Python snapshots with direct native plan, both ordinary and projected, plus SciPy and NumPy. 96 fresh processes, 6,240 exact output comparisons, zero mismatches. [Raw data](evidence/independent-kernel-r27-followup/results.json), [summary](evidence/independent-kernel-r27-followup/summary.csv); engine initialization and plan preparation separately recorded. Setup columns below show GTC plan-only (engine excluded) vs SciPy representation setup; latency columns show full fresh-output warmed calls in µs.

| Case | First GTC plan setup ms | Direct native plan ms | SciPy representation ms | Direct GTC µs | SciPy µs |
|---|---:|---:|---:|---:|---:|
| tiny | 0.551 | 0.351 | 0.456 | 12.03 | 12.43 |
| medium_sparse | 2.076 | 0.526 | 0.252 | 20.46 | 67.11 |
| rectangular | 2.103 | 0.520 | 0.230 | 20.38 | 54.08 |
| wide_sparse | 2.179 | 0.529 | 0.224 | 39.14 | 119.57 |
| wide_structural | 0.774 | 1.424 | 0.239 | 25.54 | 33.79 |
| dense_row | 4.704 | 0.751 | 0.303 | 68.46 | 1283.76 |
| empty | 0.562 | 0.451 | 0.245 | 25.69 | 21.31 |
| holdout_wide_i64 | 2.023 | 0.563 | 0.296 | 27.90 | 41.31 |

Nonempty medium/rectangular/wide/dense plan setup improved about 4–6×; direct structural ordinary plan showed a setup regression, projected structural setup improved (0.83→0.51 ms). Engine initialization remains an additional ~1–2 ms; SciPy generally still constructs its representation faster. No broad setup parity claim. Wide int64/3-lane holdout improved first-candidate 54.02→27.90 µs and beat same-run SciPy 41.31 µs in both rounds. The main panel's external SciPy 25.22 µs remains a caveat: absolute timings vary with this VM, and this is not proof of universal wide arithmetic superiority. Some fresh-output medians regress slightly relative to the first candidate; keep either method available.

## Reusable caller-owned output panel (distinct contract)

Final bound-input/output path measured on tiny, rectangular and empty with the same exact fixtures. Compare against NumPy preallocated FP64 intermediate/output workspace, SciPy CSR output-copy, plus fresh direct-native reference. Each GTC bound call includes copying changed input into its stable buffer and exact checked native execution; output is caller-owned mutable storage. NumPy preallocated pays input/output cast, SciPy pays complete output copy, all are verified immediately before next call. 24 fresh processes, 1,560 exact comparisons, zero mismatches. [Raw data](evidence/independent-kernel-r27-reuse/results.json), [summary](evidence/independent-kernel-r27-reuse/summary.csv). Workspace bytes recorded separately. Pooled median µs:

| Case | Bound GTC reusable | GTC direct fresh | NumPy preallocated | SciPy output-copy |
|---|---:|---:|---:|---:|
| tiny | 8.09 | 17.20 | 12.97 | 20.14 |
| rectangular | 19.65 | 28.24 | 194.40 | 94.17 |
| empty | 14.10 | 21.65 | 1103.99 | 24.98 |

Bound GTC beats both reusable competitors on all three observed cases in both process rounds. Tiny reusable route wins ~1.60× vs optimized NumPy; **fresh-output tiny remains slower**. The different lifetime/ownership contract is explicit and opt-in, not a misleading direct speed claim for the original API. Neither the core nor this path silently changes external library routing. Choose the native bound route for repeated stable buffers; NumPy remains a strong fresh tiny alternative, and structural projection remains workload-dependent.

## Safety, memory, cost and verification

- 296 total fresh process records across distinct scopes, 19,240 complete exact-output comparisons, zero mismatches. No total of unique scientific inputs inferred from repeated calls. All negative controls preserved: GTC rejects signed-int64 overflow while SciPy/NumPy i64 wrap on the controlled negative; FP64 loses 2^53+1 and is not admitted for that domain.
- Native narrow route has int32 scratch and a narrowed input copy, mathematically exact for its certificate; direct plan avoids transient Python coordinate materialization. Retained CSR payload/checked logical limits unchanged; bound workspace is separately charged in receipt. Process-level RSS includes interpreter/library/fixtures and sometimes same-host variation. No universal RSS improvement or measured physical power/cost-savings percentage claimed. CPU time is not joules.
- 52 native CSR unit tests pass final implementation, including exact arbitrary lane/fallback and projected layouts, malformed typed buffers, snapshots, readonly behavior, aliased outputs, closure lifecycle, late overflow transactionality, AVX2 magnitude INT64_MIN rejection and scoped budget restoration. Older ABI compatibility 7 pass/1 skip (new scoped symbol absence); C++ native ABI contract passed. Three receipt integrity tests independently confirm full coverage and frozen hash identity. No hosted CI or physical hardware claim.

## Reproduction

Use the exact base and native/Python source checkpoint corresponding to each panel; raw receipts bind both native libraries and Python source SHA-256. Full release binaries compiled from complete production sources with command documented in R26 (GCC C++17 -O3 -DNDEBUG, GMP and OpenMP; optional NeoX BLAS irrelevant). Preserve the branch baseline Python sources (`git archive <baseline> src | tar -xf - -C /path/to/old-python`), then build base and candidate native libraries from their matching sources and run:

```bash
# Install/reuse pinned CPU versions from R26. Choose one permitted CPU.
PYTHONPATH=src python benchmarks/independent_r27/benchmark_csr_chain.py \
  --library /path/to/first-candidate.so --base-library /path/to/base.so \
  --base-python /path/to/base-python/src --base aceedd6e530762c92764717e141ab31cbfd9b881 \
  --output /path/to/new/main --cpu 5 --rounds 2 --blocks 5
# Run follow-up on second checkpoint with first-candidate Python source preserved.
PYTHONPATH=src python benchmarks/independent_r27/followup_csr_chain.py \
  --library /path/to/second-candidate.so --base-library /path/to/first-candidate.so \
  --base-python /path/to/first-python/src --base f8be4705d01ad7947e85eb48923f86c2ee48b855 \
  --output /path/to/new/followup --cpu 5 --rounds 2 --blocks 5 \
  --cases tiny medium_sparse rectangular wide_sparse wide_structural dense_row empty holdout_wide_i64
PYTHONPATH=src python benchmarks/independent_r27/reused_output_csr_chain.py \
  --library /path/to/second-candidate.so --base-library /path/to/first-candidate.so \
  --base-python /path/to/first-python/src --base f8be4705d01ad7947e85eb48923f86c2ee48b855 \
  --output /path/to/new/reuse --cpu 5 --rounds 2 --blocks 5 --cases tiny rectangular empty
python benchmarks/independent_r27/summarize.py /path/to/new/main/results.json /path/to/new/main/summary.csv
PYTHONPATH=src GTC_NATIVE_LIBRARY=/path/to/second-candidate.so \
  python -m unittest discover -s tests -p 'test_csr*.py' -v
PYTHONPATH=src python -m unittest discover -s tests -p 'test_independent_csr_chain_r27_receipts.py' -v
```

Next: validate broader real-world matrix and model workloads, calibrate actual portable runtime selection with blind data, add dedicated-host/energy measurement, and optimize direct setup further without weakening exact checked semantics. This is measured progress, not an unconditional 9.9/10 or general competitor-beating claim.
