# AXIOM-GTC workload validation, 18 December 2026

This checkpoint builds on c2e2c39. The local measurements are from a shared
Linux CPU environment with AVX-512, two inference threads, PyTorch 2.10.0+cpu,
Transformers 4.57.1 and OpenBLAS 0.3.29. The scripts emit their own receipts.
See [local evidence](workload-results-2026-12-18.json) for the recorded runs.

## What passed and what remains open

| Area | Observed outcome | Remaining evidence |
|---|---|---|
| Corpus execution | Four independent windows share projection work. RoPE and causal key ranges restart at each window. Final-layer selection preserves all K/V. | Both tested paths missed 1.25× on the matched holdout. Repeat on dedicated hardware and Pythia-2.8B. |
| Workload selection | Quality and resource gates precede Pareto ranking. The balanced default minimises the geometric mean of latency, peak memory and available corpus time. Per-workload overrides remain explicit. | These are recommendations from measured receipts. Production routing needs independent confirmation. |
| Compression | The adaptive policy scales each layer's absolute tolerance by calibration RMS. Each row tries INT8, INT16 and FP32 with a second activation check. | The tighter policy stores most body rows at 16 bits. Quantify the cost on more architectures. |
| Predictions | Both 70M window policies exceeded 98% agreement and stayed below +0.005 NLL on a disjoint test region. | Full test split and 2.8B confirmation remain open. |
| Prefill | The optional AVX-512 layout packs 32 output channels together. Strict confirmation tests a fixed native route against every quality-admitted external route. | No consistent prefill win established. |
| Memory | One reusable logit backing array of 25,755,648 bytes serves 135 window batches including warm-up. Native vector capacities include panel storage. | RSS, allocator fragmentation, BLAS internals and cache effects require separate measurement. |
| Graph verification | A separate FX expression checker verifies the complete output DAG for supported frozen sharing and common subexpression elimination. It checks parameter bytes, topology, argument order, constants, dtype and device. | Structural equality only. No theorem about arbitrary rewrites, aliasing, numerical error or a full Transformer lowering. |
| Context | A one-layer, two-head synthetic NeoX checked at 8192, 8193, 16384, 16385, 32767 and 32768 against a PyTorch final-query oracle. Max absolute error below 0.0000001. | The native KV budget of 15 million elements per bank and model-declared context still apply. No pretrained 32K claim. |
| Large model | Streamed verified Pythia-6.9B weights through all 32 blocks and 128 mixed projections. All 48 predictions matched. NLL increased by 0.00001311. | Small teacher-forced fixture. The vocabulary and norms remain dense. No resident 7B serving, throughput or full-corpus claim. |
| Adaptive training | All 70,426,624 parameters received gradients. 1,189 rows changed precision over 64 steps. Validation NLL declined from 4.8021 through 4.4819 to 4.4738. | This is an early learning curve with FP32 master weights. Longer runs, multiple seeds and export parity remain open. |
| Accelerators | CUDA timing synchronises around each sample. GPU and AMX reports now include tail latency. | No GPU device or AMX support here. Run dedicated workflows on compatible hosts. |
| Hardening | Differential ABI tests cover 600 random window configurations across precision and residual modes, each with valid and invalid calls. Distribution smoke builds the native library and wheel from the sdist. Isolated workers use single-threaded BLAS inside the memory cap. | The Python wheel still needs a separately installed native library. LeakSanitizer requires an untraced host. |

## Fixed corpus comparison

WikiText-2 raw test, 4095 targets from token offset 65536, 64-token windows,
stride 32 and batches of four. Both implementations omit the final input token
and project the identical scored rows. Both use the same loss and prediction
code. Four alternating rounds after separate warm-up give the ratio of
median elapsed times. Independent baseline measurements apply to each pair.

| Native path | Median dense s | Median native s | Speedup | Agreement | NLL delta |
|---|---:|---:|---:|---:|---:|
| AVX-512 panels | 5.2274 | 4.5812 | 1.141× | 99.32% | −0.001338 |
| OpenBLAS | 5.1721 | 5.6564 | 0.914× | 99.39% | −0.001343 |

The optional panel layout adds 89,260,032 bytes for this model. Its total
native backing capacity was 276,341,504 bytes versus 191,275,776 for BLAS.
The memory cost makes this a speed option to benchmark before enabling.
The 1.44× exploratory 2047-position measurement used all logits on dense
and selected logits on native. It is excluded from speed admission.
The first calibration trial at 0.001 yielded 97.46% agreement. The final
0.0001 tolerances were chosen before measuring the separate 4095 targets.
Timings may vary under load. Keep the 1.25× requirement unchanged.

## Reproduction

Use the CPU dependencies and native build in the native mixed evidence
workflow. Run the scripts from the repository root with a fresh results
directory. For the dedicated 6.9B probe provide the local Hugging Face
snapshot at revision c0e3eee36dc47af0c49f361c74cfe459c09f7f23. Both
safetensors shards are verified using their published SHA-256 digests.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2
export GTC_NATIVE_LIBRARY="$PWD/build/native/libaxiom_gtc_native.so"
ctest --test-dir build/native --output-on-failure
python -m unittest discover -s tests
bash scripts/check_distribution.sh
RUN_PANELS=1 bash scripts/validate_workloads.sh build/workload-validation
python benchmarks/streamed_neox.py "$PYTHIA_69B_SNAPSHOT" --large
```

Omit RUN_PANELS on CPUs lacking AVX-512F/BW. Use the paired script for
the matched comparison. The selection utility evaluates independent corpus
arms separately from joint fixture candidates, so a batched route never
inherits a different implementation's decoding or fixture scores.

## Verification details

Local regression run with OpenBLAS and Rust 1.85.1 enabled, 487 discovered,
486 passed, one CUDA skip. Release and ASan/UBSan CTest each passed 2/2.
Leak detection was disabled after LeakSanitizer rejected the traced host.
The initial isolated-worker failures were resolved by bounding the worker's
BLAS and OpenMP thread counts. The source distribution, wheel, installed
Python imports, rebuilt native tests and loaded shared object passed.

The first multi-route ONNX run was killed after six of seven workloads.
The narrower prefill rerun used the explicit PyTorch, ONNX FP32, dynamic INT8,
native mixed and panel paths. Across six held-out prompts per workload the
confirmed panel path achieved 1.234×, 0.831× and 0.858× paired median
speedups vs ONNX FP32 for 8 all-logit, 64 all-logit and 64 last-only prompts.
The 128 last-only case had no confirmed native route. Zero of four passed
the joint test against every admitted external baseline. The short prompt
ratio alone does not establish a win. Run the prefill subset independently
with the same model and library arguments and the option
`--panel-prefill-only` on `benchmarks/onnx_native_model.py`.
